import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub.errors import LocalEntryNotFoundError

from decoder.source_cache import load_cached_source


class SourceCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.remote = self.root / 'remote'
        self.remote.mkdir()
        # Deliberately nonalphabetical source order must be preserved.
        self.files = ['z.parquet', 'a.parquet']
        for name, ids, languages in (
            ('z.parquet', [0, 1, 2], ['French', 'English', 'English']),
            ('a.parquet', [3, 4, 5], ['English', 'French', 'English']),
        ):
            pq.write_table(pa.table({'text': [str(i) for i in ids], 'language': languages}),
                           self.remote / name)
        self.spec = dict(repo='owner/source', config='part', split='train', revision='a' * 40)
        self.cache = self.root / 'cache'
        self.downloads = []
        self.fail_on = None
        self.builder = SimpleNamespace(config=SimpleNamespace(data_files={
            'train': [f"hf://datasets/owner/source@{'a' * 40}/{name}" for name in self.files]}))

        def resolve(path, revision):
            return SimpleNamespace(repo_type='dataset', repo_id=self.spec['repo'],
                                   revision=revision, path_in_repo=path.rsplit('/', 1)[-1])

        def download(*, repo_id, filename, revision, cache_dir, local_files_only=False, **kwargs):
            local = Path(cache_dir) / revision / filename
            if local_files_only:
                if local.exists():
                    return str(local)
                raise LocalEntryNotFoundError('Not cached')
            if filename == self.fail_on:
                raise ConnectionError('Simulated download failure')
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.remote / filename, local)
            self.downloads.append((repo_id, revision, filename))
            return str(local)

        self.builder_patch = patch('datasets.load_dataset_builder', return_value=self.builder)
        self.build = self.builder_patch.start()
        self.addCleanup(self.builder_patch.stop)
        fs_patch = patch('huggingface_hub.HfFileSystem', return_value=SimpleNamespace(resolve_path=resolve, open=lambda path, *args, **kwargs: (self.remote / path.rsplit('/', 1)[-1]).open('rb')))
        fs_patch.start()
        self.addCleanup(fs_patch.stop)
        download_patch = patch('huggingface_hub.hf_hub_download', side_effect=download)
        self.download = download_patch.start()
        self.addCleanup(download_patch.stop)

        def read_group(source, filename, group, metadata, token):
            if filename == self.fail_on:
                raise ConnectionError('Simulated download failure')
            self.downloads.append((source['repo'], source['revision'], filename))
            return pq.ParquetFile(self.remote / filename).read_row_group(group)
        group_patch = patch('decoder.source_cache._read_remote_row_group', side_effect=read_group)
        self.read_group = group_patch.start()
        self.addCleanup(group_patch.stop)

    def load(self, count, start=0, **kwargs):
        return load_cached_source(self.spec, cache_root=self.cache, start_row=start,
                                  row_count=count, **kwargs)

    def test_expanding_and_overlapping_ranges_only_download_missing_shards(self):
        first = self.load(2)
        fingerprint = first._fingerprint
        self.assertEqual(list(first['text']), ['0', '1'])
        self.assertEqual(len(self.downloads), 1)
        self.assertEqual(list(self.load(4)['text']), ['0', '1', '2', '3'])
        self.assertEqual(len(self.downloads), 2)
        self.assertEqual(list(self.load(3, start=1)['text']), ['1', '2', '3'])
        self.assertEqual(len(self.downloads), 2)
        self.assertEqual(self.load(2)._fingerprint, fingerprint)
        self.assertEqual(list(first['text']), ['0', '1'])
        self.assertEqual(self.build.call_count, 1)

    def test_exact_range_is_fully_offline_and_existing_shards_need_no_remote_metadata(self):
        self.load(2)
        self.download.reset_mock()
        self.build.side_effect = AssertionError('No remote metadata should be fetched')
        self.load(2)
        self.download.assert_not_called()
        self.assertEqual(list(self.load(1, start=1)['text']), ['1'])
        self.assertTrue(all(call.kwargs.get('local_files_only') for call in self.download.call_args_list))
        self.assertEqual(len(self.downloads), 1)

    def test_filters_reuse_same_raw_shards_and_offsets_count_matching_rows(self):
        self.load(4)
        downloads = len(self.downloads)
        english = dict(filters={'language': 'English'})
        self.assertEqual(list(self.load(3, **english)['text']), ['1', '2', '3'])
        self.assertEqual(list(self.load(2, start=1, **english)['text']), ['2', '3'])
        self.assertEqual(len(self.downloads), downloads)

    def test_eof_and_zero_requests_produce_valid_empty_or_partial_datasets(self):
        partial = self.load(20, start=5)
        self.assertEqual(list(partial['text']), ['5'])
        exact = self.load(1, start=5)
        self.assertEqual(partial._fingerprint, exact._fingerprint)
        self.assertEqual(partial.cache_files, exact.cache_files)
        self.assertEqual(len(self.load(2, start=20)), 0)
        self.assertEqual(len(self.load(0)), 0)
        self.assertEqual(len(self.downloads), 1)

    def test_failed_extension_keeps_prior_range_and_reuses_successful_downloads(self):
        first = self.load(2)
        self.fail_on = 'a.parquet'
        with self.assertRaises(Exception):
            self.load(4)
        self.assertEqual(list(self.load(2)['text']), ['0', '1'])
        self.assertEqual(self.load(2)._fingerprint, first._fingerprint)
        self.fail_on = None
        self.assertEqual(list(self.load(4)['text']), ['0', '1', '2', '3'])
        self.assertEqual([item[-1] for item in self.downloads], self.files)

    def test_revisions_have_separate_caches_and_invalid_ranges_are_rejected(self):
        first = self.load(2)
        self.spec = {**self.spec, 'revision': 'b' * 40}
        second = self.load(2)
        self.assertNotEqual(first._fingerprint, second._fingerprint)
        self.assertEqual(len(self.downloads), 2)
        self.spec['revision'] = 'main'
        with self.assertRaisesRegex(ValueError, 'commit hash'):
            self.load(2)
        self.spec['revision'] = 'b' * 40
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                self.load(value)

    def test_old_local_range_fingerprint_survives_cache_growth_and_disk_reload(self):
        original = self.load(2)
        del original
        self.load(6)
        reopened = self.load(2)
        self.assertEqual(list(reopened['text']), ['0', '1'])
        manifests = list(self.cache.glob('source-shards/*/manifest.json'))
        manifest = json.loads(manifests[0].read_text())
        self.assertEqual([entry['rows'] for entry in manifest['files']], [3, 3])

    def test_notebook_resume_remains_compatible_after_shared_cache_extension(self):
        import ast
        import copy
        import datasets
        import torch
        from torch.utils.data import DataLoader
        from decoder.packing import pack_dataset, CausalLMCollator
        from decoder.sampling import ResumableBatchSampler
        from decoder.tokenizers import ByteTokenizer
        from decoder.training_session import source_text_rows
        from tests.test_resume import ResumeTests

        def notebook_cell(argument):
            tree = ast.parse((Path(__file__).parents[1] / 'notebook.py').read_text())
            node = copy.deepcopy(next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and argument in [a.arg for a in node.args.args]))
            node.decorator_list = []
            scope = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'notebook.py', 'exec'), scope)
            return scope['_']

        recipe = dict(dataset=self.spec, source_range=dict(start_row=0, row_count=3),
            validation={**self.spec, 'row_count': 2, 'text_column': 'text'},
            source_cache=dict(train=1, validation=1),
            preprocessing=dict(document_shuffle_seed=123, text_column='text'),
            packing=dict(context_length=3, eot_id=256),
            loading=dict(train_sampler=dict(batch_size=1, shuffle=True, seed=123, drop_last=False),
                train_generator_seed=123, validation_batch_size=1, validation_drop_last=False))
        plan = dict(recipe=recipe, model_path=None, new_data=False,
                    cache_dir=str(self.cache), saved_loader_specs=None)
        tokenizer = ByteTokenizer()

        def prepare():
            cache, train, val = notebook_cell('source_text_rows')(
                Path, datasets, load_cached_source, None, recipe, plan, source_text_rows)
            collator, train_packed, val_packed = notebook_cell('pack_dataset')(
                CausalLMCollator, cache, pack_dataset, recipe, tokenizer, train, val)
            return notebook_cell('ResumableBatchSampler')(
                DataLoader, ResumableBatchSampler, collator, recipe, plan,
                train_packed, val_packed, torch)

        fixture = ResumeTests()
        original = fixture.make_decoder()
        original.GPT_CONFIG['vocab_size'] = 257
        original.reset_weights()
        original.train(*prepare(), 1, max_updates=1)
        path = original.save_checkpoint(self.root / 'partial')
        payload = torch.load(path, weights_only=True)
        self.load(6)  # A second model requests a larger range in the same session.
        plan.update(model_path=str(path), saved_loader_specs=payload['training_state']['loader_specs'])
        restored = fixture.make_decoder()
        restored.resume(path, *prepare())
        self.assertTrue(restored.training_state['epoch_complete'])
        self.assertEqual(len(self.downloads), 2)

    def test_nonzero_initial_range_never_downloads_earlier_row_groups(self):
        pq.write_table(pa.table({'text': [str(i) for i in range(10)]}),
                       self.remote / 'z.parquet', row_group_size=2)
        self.assertEqual(list(self.load(4, start=4)['text']), ['4', '5', '6', '7'])
        self.assertEqual([call.args[2] for call in self.read_group.call_args_list], [2, 3])
        self.assertEqual(list(self.load(4, start=2)['text']), ['2', '3', '4', '5'])
        self.assertEqual([call.args[2] for call in self.read_group.call_args_list], [2, 3, 1])
        self.assertFalse(any(call.args[2] == 0 for call in self.read_group.call_args_list))

    def test_existing_whole_shard_downloads_are_read_locally(self):
        self.download(repo_id=self.spec['repo'], repo_type='dataset', filename='z.parquet',
                      revision=self.spec['revision'], cache_dir=str(self.cache/'hub'))
        self.assertEqual(list(self.load(1, start=2)['text']), ['2'])
        self.read_group.assert_not_called()
