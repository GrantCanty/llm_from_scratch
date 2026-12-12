"""Tests for shuffled Parquet row-group streaming, caching, overlap guard, and exact resume."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from decoder import Decoder
from decoder.packing import CausalLMCollator
from decoder.source_cache import check_split_overlap, plan_row_groups
from decoder.streaming import ShuffledRowGroupLoader
from decoder.tokenizers import ByteTokenizer


class FakeShardFixture:
    """Writes multi-row-group local Parquet shards and serves them through source_cache."""

    def __init__(self, root: Path, texts_by_file):
        self.root = root
        self.remote_dir = root / 'remote'
        self.cache_dir = root / 'cache'
        self.remote_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.revision = 'a' * 40
        self.spec = {
            'repo': 'example/fineweb',
            'config': 'CC-MAIN-2013-20',
            'split': 'train',
            'revision': self.revision,
        }
        self.files = {}
        self.download_calls = []
        for filename, groups in texts_by_file.items():
            path = self.remote_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            schema = pa.schema([('text', pa.large_string())])
            with pq.ParquetWriter(path, schema) as writer:
                for group_texts in groups:
                    writer.write_table(pa.table({'text': pa.array(group_texts, type=pa.large_string())}))
            self.files[filename] = path

    def patches(self):
        fixture = self

        def fake_manifest(source, directory, token):
            manifest = {
                'version': 1,
                'source': source,
                'files': [{'filename': name, 'rows': None} for name in sorted(fixture.files)],
            }
            manifest_path = directory / 'manifest.json'
            import json
            manifest_path.write_text(json.dumps(manifest))
            return manifest

        def fake_metadata(source, entry, directory, hub_cache, token):
            return pq.read_metadata(fixture.files[entry['filename']])

        def fake_read_remote(source, filename, group, metadata, token):
            fixture.download_calls.append((filename, group))
            return pq.ParquetFile(fixture.files[filename]).read_row_group(group)

        return (
            patch('decoder.source_cache._source_manifest', side_effect=fake_manifest),
            patch('decoder.source_cache._parquet_metadata', side_effect=fake_metadata),
            patch('decoder.source_cache._read_remote_row_group', side_effect=fake_read_remote),
            patch('decoder.source_cache._cached_full_shard', return_value=None),
        )


def _apply_patches(patches):
    for p in patches:
        p.start()


def _stop_patches(patches):
    for p in reversed(patches):
        p.stop()


class TestSplitOverlap(unittest.TestCase):
    def test_different_configs_or_repos_do_not_overlap(self):
        train = {'repo': 'HuggingFaceFW/fineweb', 'config': 'CC-MAIN-2013-20', 'split': 'train'}
        val = {'repo': 'HuggingFaceFW/fineweb', 'config': 'CC-MAIN-2013-48', 'split': 'train'}
        test = {'repo': 'PleIAs/common_corpus', 'config': None, 'split': 'train'}
        check_split_overlap(train, 0, 1_500_000, val, 0, 30_000)
        check_split_overlap(train, 0, 1_500_000, test, 0, 60_000)

    def test_disjoint_ranges_same_split_pass(self):
        spec = {'repo': 'example/ds', 'config': 'default', 'split': 'train'}
        check_split_overlap(spec, 0, 100, spec, 100, 50)
        check_split_overlap(spec, 100, 50, spec, 0, 100)

    def test_overlapping_ranges_same_split_raise(self):
        spec = {'repo': 'example/ds', 'config': 'default', 'split': 'train'}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            check_split_overlap(spec, 0, 101, spec, 100, 50, name_a='train', name_b='validation')


class TestShuffledRowGroupLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        texts = {
            'shard_0.parquet': [
                [f's0g0 doc {i} hello world' for i in range(6)],
                [f's0g1 doc {i} foo bar baz' for i in range(6)],
            ],
            'shard_1.parquet': [
                [f's1g0 doc {i} alpha beta gamma' for i in range(6)],
                [f's1g1 doc {i} delta epsilon zeta' for i in range(6)],
            ],
        }
        self.fixture = FakeShardFixture(self.root, texts)
        self.patches = self.fixture.patches()
        _apply_patches(self.patches)
        self.tokenizer = ByteTokenizer()

    def tearDown(self):
        _stop_patches(self.patches)
        self.tmp.cleanup()

    def _make_loader(self, *, start_row=0, row_count=24, batch_size=2, seed=42, prefetch_groups=2):
        return ShuffledRowGroupLoader.from_source(
            self.fixture.spec, self.tokenizer,
            cache_root=self.fixture.cache_dir,
            start_row=start_row, row_count=row_count,
            batch_size=batch_size, context_length=16,
            shuffle=True, seed=seed, prefetch_groups=prefetch_groups,
            tokenizer_id='byte-utf8:1',
        )

    def test_plan_clips_boundary_row_groups_without_downloading_data(self):
        plan = plan_row_groups(
            self.fixture.spec, cache_root=self.fixture.cache_dir,
            start_row=3, row_count=10,
        )
        self.assertEqual(self.fixture.download_calls, [])
        self.assertEqual(plan['actual_row_count'], 10)
        slices = [(p['filename'], p['group'], p['slice_start'], p['slice_stop']) for p in plan['packets']]
        self.assertEqual(slices, [
            ('shard_0.parquet', 0, 3, 6),
            ('shard_0.parquet', 1, 0, 6),
            ('shard_1.parquet', 0, 0, 1),
        ])

    def test_caches_each_row_group_once_and_reuses_on_second_pass(self):
        loader = self._make_loader(prefetch_groups=2)
        batches_1 = list(loader)
        loader.close()
        self.assertGreater(len(batches_1), 0)
        self.assertEqual(len(self.fixture.download_calls), 4)
        self.assertEqual(len(set(self.fixture.download_calls)), 4)

        loader2 = self._make_loader(prefetch_groups=0)
        batches_2 = list(loader2)
        loader2.close()
        # No new remote downloads on second run!
        self.assertEqual(len(self.fixture.download_calls), 4)
        self.assertEqual(len(batches_1), len(batches_2))
        for b1, b2 in zip(batches_1, batches_2):
            self.assertTrue(torch.equal(b1['input_ids'], b2['input_ids']))
            self.assertTrue(torch.equal(b1['labels'], b2['labels']))

    def test_mid_run_cursor_resume_matches_uninterrupted_batches(self):
        full_loader = self._make_loader(batch_size=2, seed=77, prefetch_groups=0)
        all_batches = list(full_loader)
        full_loader.close()
        self.assertGreaterEqual(len(all_batches), 4)

        split = len(all_batches) // 2
        part1 = self._make_loader(batch_size=2, seed=77, prefetch_groups=0)
        it = iter(part1)
        got_first = [next(it) for _ in range(split)]
        part1.commit_batches(split)
        cursor = part1.state_dict()
        part1.close()

        part2 = self._make_loader(batch_size=2, seed=77, prefetch_groups=0)
        part2.load_state_dict(cursor)
        got_second = list(part2)
        part2.close()

        reconstructed = got_first + got_second
        self.assertEqual(len(reconstructed), len(all_batches))
        for expected, actual in zip(all_batches, reconstructed):
            self.assertTrue(torch.equal(expected['input_ids'], actual['input_ids']))
            self.assertTrue(torch.equal(expected['labels'], actual['labels']))

    def test_decoder_train_and_resume_exact_streaming(self):
        # Small validation loader using fixed packed-like batches.
        collator = CausalLMCollator(16, self.tokenizer.eot_token)
        val_items = [{'input_ids': list(range(10)), 'document_ids': [0] * 10}]
        val_loader = DataLoader(val_items, batch_size=1, shuffle=False, collate_fn=collator)

        ckpt_path = self.root / 'stream_ckpt.pth'
        train1 = self._make_loader(batch_size=2, seed=99, prefetch_groups=1)
        d1 = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=16, vocab_size=257, seed=123)
        d1.train(train1, val_loader, num_epochs=1, max_updates=2, eval_freq=10, eval_iter=1,
                 learning_rate=1e-3, warmup_steps=0, adaptive_clip=False)
        d1.save_checkpoint(str(ckpt_path))
        train1.close()

        # Verify stream_state was persisted in the checkpoint.
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        self.assertIn('stream_state', payload['training_state'])
        self.assertFalse(payload['training_state']['stream_state']['done'])
        self.assertEqual(payload['training_state']['loader_specs']['train']['kind'], 'shuffled_row_group_stream')

        # Resume from checkpoint and finish the epoch.
        train2 = self._make_loader(batch_size=2, seed=99, prefetch_groups=1)
        d2 = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=16, vocab_size=257, seed=123)
        d2.resume(str(ckpt_path), train2, val_loader)
        train2.close()
        self.assertTrue(d2.training_state['epoch_complete'])
        self.assertTrue(d2.training_state['stream_state']['done'])
        self.assertGreater(d2.training_state['updates'], 2)

        # Mismatched seed must fail validation before touching weights.
        bad_loader = self._make_loader(batch_size=2, seed=100, prefetch_groups=0)
        d3 = Decoder(n_layers=1, n_heads=2, emb_dim=8, context_length=16, vocab_size=257, seed=123)
        with self.assertRaisesRegex(ValueError, 'differs from the checkpoint'):
            d3.resume(str(ckpt_path), bad_loader, val_loader)
        bad_loader.close()


if __name__ == '__main__':
    unittest.main()
