import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader

from decoder.automatic_checkpoints import AutomaticCheckpointer
from decoder.experiments import (checkpoint_summary, fork_checkpoint, run_experiments,
                                 _source, _pack, prepare_branch)
from decoder.packing import CausalLMCollator
from decoder.sampling import ResumableBatchSampler
from decoder.tokenizers import ByteTokenizer
from decoder.source_cache import load_legacy_source
from tests import test_source_cache, test_resume


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.source = test_source_cache.SourceCacheTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        self.root = self.source.root
        self.recipe = dict(dataset=self.source.spec,
            source_range=dict(start_row=0, row_count=6),
            validation={**self.source.spec, 'row_count': 2, 'text_column': 'text'},
            tokenizer=dict(library='decoder.ByteTokenizer', encoding='utf-8', library_version='1'),
            preprocessing=dict(document_shuffle_seed=123, text_column='text', allowed_special='all'),
            packing=dict(schema_version=2, context_length=3, eot_id=256),
            source_cache=dict(train=1, validation=1),
            loading=dict(train_sampler=dict(batch_size=1, seed=123, shuffle=False, drop_last=False),
                train_generator_seed=123, validation_batch_size=1, validation_drop_last=False))
        tokenizer = ByteTokenizer()
        raw = _source(self.recipe['dataset'], self.source.cache, start_row=0, row_count=6,
                      text_column='text', cached=True)
        val = _source(self.recipe['validation'], self.source.cache, start_row=0, row_count=2,
                      text_column='text', cached=True)
        packed = _pack(raw.shuffle(seed=123), self.recipe, tokenizer, 'text', self.source.cache)
        validation = _pack(val, self.recipe, tokenizer, 'text', self.source.cache)
        collator = CausalLMCollator(3, 256)
        train = DataLoader(packed, batch_sampler=ResumableBatchSampler(packed, 1, seed=123, shuffle=False),
                           collate_fn=collator, generator=torch.Generator().manual_seed(123))
        val_loader = DataLoader(validation, batch_size=1, collate_fn=collator)
        model = test_resume.ResumeTests().make_decoder()
        model.GPT_CONFIG['vocab_size'] = 257
        model.reset_weights()
        model.checkpoint_metadata = self.recipe
        model.train(train, val_loader, 1, eval_freq=100, eval_iter=1,
            warmup_steps=1, lr_sustain_steps=1, lr_decay='cosine', decay_steps=4,
            checkpoint_lr_milestones=True,
            on_evaluation=AutomaticCheckpointer(self.root / 'original', run_id='original',
                                              every_evals=0, metadata=self.recipe))
        self.parent = next((self.root/'original'/'checkpoints').glob('last_peak*/model.pth'))
        self.baseline = next((self.root/'original'/'checkpoints').glob('first_floor*/model.pth'))

    def test_explicit_fork_changes_schedule_but_preserves_optimizer_cursor_and_parent(self):
        before = hashlib.sha256(self.parent.read_bytes()).hexdigest()
        path = self.root / 'fork.pth'
        fork_checkpoint(self.parent, path, overrides={'min_lr_ratio': .05}, lineage={'parent': 'original'})
        original = torch.load(self.parent, weights_only=True)
        branch = torch.load(path, weights_only=True)
        self.assertEqual(branch['training_config']['min_lr_ratio'], .05)
        self.assertEqual(branch['training_state']['lr_schedule']['min_lr_ratio'], .05)
        self.assertEqual(branch['training_state']['sampler_state']['position'],
                         original['training_state']['sampler_state']['position'])
        for name, value in original['model_state_dict'].items():
            torch.testing.assert_close(value, branch['model_state_dict'][name], rtol=0, atol=0)
        self.assertEqual(hashlib.sha256(self.parent.read_bytes()).hexdigest(), before)
        with self.assertRaises(ValueError):
            fork_checkpoint(self.parent, self.parent, overrides={}, lineage={})
        with self.assertRaises(ValueError):
            fork_checkpoint(self.parent, path, overrides={'accumulation_steps': 9}, lineage={})

    def test_two_variants_match_floor_budget_and_use_identical_heldout_data(self):
        self.assertEqual(checkpoint_summary(self.baseline)['lr_phase'], 'minimum')
        api = Mock()
        uploaded = {}
        def observe_upload(**kwargs):
            folder = Path(kwargs['folder_path'])
            uploaded[str(folder)] = hashlib.sha256((folder / 'model.pth').read_bytes()).hexdigest()
        api.upload_folder.side_effect = observe_upload
        with patch('torch.cuda.is_available', return_value=False), patch('torch.mps.is_available', return_value=False):
            report = run_experiments(baseline_path=self.baseline,
                parents=[dict(path=self.parent, reference={'filename': 'last_peak'}),
                         dict(path=next((self.root/'original'/'checkpoints').glob('first_peak*/model.pth')),
                              reference={'filename': 'first_peak'})],
                variants=[dict(name='control', overrides={}), dict(name='lower_floor', overrides={'min_lr_ratio': .05})],
                output_directory=self.root/'experiment', run_id='experiment', cache_root=self.source.cache,
                flash_attn_func=None, baseline_reference={'filename': 'first_floor'},
                evaluation_rows=2, evaluation_batch_size=1, every_evals=0, api=api, repo_id='owner/models')
        self.assertEqual(len(report['cases']), 4)
        self.assertEqual(report['cases'][0]['loss_delta'], 0.)
        self.assertTrue(all(case['matched_baseline_tokens'] for case in report['cases']))
        original = torch.load(self.baseline, weights_only=True)
        control = torch.load(report['cases'][0]['checkpoint'], weights_only=True)
        for name, value in original['model_state_dict'].items():
            torch.testing.assert_close(value, control['model_state_dict'][name], rtol=0, atol=0)
        self.assertTrue((self.root/'experiment'/'comparison.json').is_file())
        self.assertFalse(list((self.root/'experiment').glob('*/.fork_input.pth')))
        self.assertEqual(len(self.source.downloads), 2)
        api.upload_file.assert_called_once()
        for folder, digest in uploaded.items():
            self.assertEqual(hashlib.sha256((Path(folder) / 'model.pth').read_bytes()).hexdigest(), digest)

    def test_legacy_reader_preserves_original_fingerprint_without_streaming_prefix(self):
        import datasets
        from decoder.training_session import source_text_rows
        legacy_root = self.root / 'legacy'
        args = dict(repo=self.source.spec['repo'], config='part', split='train',
                    revision=self.source.spec['revision'], start_row=3, row_count=2, text_column='text')
        class Stream:
            def skip(self, count):
                self.start = count
                return self
            def take(self, count):
                return [{'text': str(i)} for i in range(self.start, self.start + count)]
        with patch('datasets.load_dataset', return_value=Stream()):
            original = datasets.Dataset.from_generator(source_text_rows,
                features=datasets.Features({'text': datasets.Value('large_string')}),
                cache_dir=str(legacy_root/'source'), gen_kwargs=args)
        fingerprint = original._fingerprint
        del original
        import shutil
        shutil.rmtree(legacy_root/'source')
        with patch('datasets.load_dataset', side_effect=AssertionError('Do not stream/skip prefix')):
            restored = load_legacy_source(self.source.spec, cache_root=legacy_root,
                start_row=3, row_count=2, text_column='text')
        self.assertEqual(restored._fingerprint, fingerprint)
        self.assertEqual(list(restored['text']), ['3', '4'])
