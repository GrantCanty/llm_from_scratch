import copy
import unittest
from unittest.mock import patch

from decoder.training_session import continuation_plan, source_text_rows


class TrainingSessionTests(unittest.TestCase):
    def checkpoint(self, complete=False):
        return {
            'format': 'llm_by_scratch.training_checkpoint', 'format_version': 1,
            'model_config': {'context_length': 8},
            'metadata': {
                'source_range': {'start_row': 100, 'row_count': 50},
                'dataset': dict(repo='source', config='part', split='train', revision='fixed'),
                'validation': dict(repo='source', config='val', split='train', revision='fixed',
                                   row_count=10, text_column='text'),
                'tokenizer': dict(encoding='gpt2', library_version='1'),
                'preprocessing': dict(document_shuffle_seed=123, text_column='text'),
                'packing': dict(schema_version=2, context_length=8, eot_id=256),
                'prepared_dataset': {'fingerprint': 'old'},
            },
            'training_state': {
                'checkpoint_safe': True, 'epoch_complete': complete,
                'loader_generators': {'loader': 'state'}, 'val_loader_generators': {},
                'loader_specs': {
                    'train': {'num_workers': 0, 'resumable_batch_sampler': dict(
                        dataset_length=100, batch_size=4, shuffle=True, seed=5, drop_last=False)},
                    'val': dict(num_workers=0, batch_size=3, drop_last=False,
                                sampler='SequentialSampler'),
                },
            },
        }

    def test_interrupted_range_and_loader_settings_are_restored(self):
        checkpoint = self.checkpoint()
        original = copy.deepcopy(checkpoint)
        recipe, new_data = continuation_plan(checkpoint, 900)
        self.assertFalse(new_data)
        self.assertEqual(recipe['source_range'], dict(start_row=100, row_count=50))
        self.assertEqual(recipe['loading']['train_sampler']['batch_size'], 4)
        self.assertEqual(recipe['loading']['validation_batch_size'], 3)
        self.assertEqual(recipe['prepared_dataset']['fingerprint'], 'old')
        self.assertEqual(checkpoint, original)

    def test_completed_range_advances_once_with_new_requested_size(self):
        recipe, new_data = continuation_plan(self.checkpoint(True), 900)
        self.assertTrue(new_data)
        self.assertEqual(recipe['source_range'], dict(start_row=150, row_count=900))
        self.assertNotIn('prepared_dataset', recipe)

    def test_legacy_recipe_fills_missing_fields_without_overwriting_saved_values(self):
        checkpoint = self.checkpoint()
        del checkpoint['metadata']['source_range']
        with self.assertRaisesRegex(ValueError, 'source_range.start_row'):
            continuation_plan(checkpoint, 20)
        recipe, _ = continuation_plan(checkpoint, 20, {
            'source_range': dict(start_row=12, row_count=40),
            'packing': {'context_length': 999},
        })
        self.assertEqual(recipe['source_range']['start_row'], 12)
        self.assertEqual(recipe['packing']['context_length'], 8)

    def test_weights_only_unsafe_and_incompatible_loaders_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'weights-only'):
            continuation_plan({}, 10)
        checkpoint = self.checkpoint()
        checkpoint['training_state']['checkpoint_safe'] = False
        with self.assertRaisesRegex(ValueError, 'safe'):
            continuation_plan(checkpoint, 10)
        checkpoint = self.checkpoint()
        del checkpoint['training_state']['loader_specs']['train']['resumable_batch_sampler']
        with self.assertRaisesRegex(ValueError, 'ResumableBatchSampler'):
            continuation_plan(checkpoint, 10)

    def test_stream_skip_uses_source_rows_and_pinned_revision(self):
        class Stream:
            def __init__(self, rows):
                self.rows = rows
            def skip(self, count):
                return Stream(self.rows[count:])
            def take(self, count):
                return self.rows[:count]
        stream = Stream([{'text': str(i)} for i in range(10)])
        with patch('datasets.load_dataset', return_value=stream) as load:
            rows = list(source_text_rows('repo', 'config', 'train', 'commit', 4, 3, 'text'))
        self.assertEqual(rows, [{'text': '4'}, {'text': '5'}, {'text': '6'}])
        self.assertEqual(load.call_args.args, ('repo', 'config'))
        self.assertEqual(load.call_args.kwargs['revision'], 'commit')
        self.assertTrue(load.call_args.kwargs['streaming'])


class RunArtifactsTests(unittest.TestCase):
    def test_strict_json_keeps_history_and_converts_tensors_and_nonfinite_values(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        import numpy as np
        import torch
        from decoder.training_session import write_run_metrics, upload_run
        from unittest.mock import Mock

        decoder = SimpleNamespace(
            evaluation_history=[dict(split='validation', loss=2., accuracy=.25,
                perplexity=7.389, bits_per_byte=1.5, loss_by_pos=torch.tensor([2., float('nan')]),
                train_loss=1.8, train_perplexity=6.05)],
            training_state=dict(epoch=1, epoch_complete=True, updates=12, scored_tokens=500),
            checkpoint_metadata={'source_range': dict(start_row=30, row_count=20)},
            GPT_CONFIG={'context_length': 2, 'flash_attn_func': lambda: None},
            training_config={'learning_rate': .001},
            training_history=[{'loss': np.float32(2.), 'grad_norm': float('inf')}],
            training_results=([2.],),
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            report = write_run_metrics(decoder, folder / 'metrics.json', run_id='date-time-UTC',
                                       status='evaluated')
            loaded = json.loads((folder / 'metrics.json').read_text())
            self.assertEqual(loaded, report)
            self.assertEqual(loaded['evaluation_history'][0]['loss_by_pos'], [2., None])
            self.assertIsNone(loaded['training_history'][0]['grad_norm'])
            self.assertNotIn('flash_attn_func', loaded['model_config'])
            self.assertEqual(loaded['summary']['train']['loss'], 1.8)
            api = Mock()
            with self.assertRaises(FileNotFoundError):
                upload_run(api, 'owner/model', folder, 'date-time-UTC')
            api.upload_folder.assert_not_called()
            (folder / 'model.pth').write_bytes(b'checkpoint')
            upload_run(api, 'owner/model', folder, 'date-time-UTC')
            kwargs = api.upload_folder.call_args.kwargs
            self.assertEqual(kwargs['path_in_repo'], 'date-time-UTC')
            self.assertEqual(kwargs['allow_patterns'], ['model.pth', 'metrics.json', '*.png'])
            self.assertEqual(kwargs['repo_id'], 'owner/model')

    def test_evaluation_preserves_rng_loader_state_and_model_mode(self):
        import torch
        from tests.test_resume import ResumeTests
        from decoder.tokenizers import ByteTokenizer
        from decoder.training_session import evaluate_split
        fixture = ResumeTests()
        decoder = fixture.make_decoder()
        decoder.GPT_CONFIG['vocab_size'] = 257
        decoder.reset_weights()
        loader = fixture.loaders()[1]
        rng = torch.get_rng_state().clone()
        generator = loader.generator.get_state().clone()
        metrics = evaluate_split(decoder, loader, ['Hi', 'Ok'], ByteTokenizer(), bpb_rows=1)
        self.assertTrue(decoder.decoder_model.training)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        torch.testing.assert_close(loader.generator.get_state(), generator, rtol=0, atol=0)
        self.assertEqual(metrics['bpb_documents'], 1)
        self.assertGreater(metrics['scored_tokens'], 0)
        self.assertGreater(metrics['bits_per_byte'], 0)

    def test_notebook_automatically_evaluates_exports_and_uploads(self):
        import ast
        import copy
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        import datasets
        from torch.utils.data import DataLoader
        from tests.test_resume import ResumeTests
        from decoder.packing import pack_dataset, CausalLMCollator
        from decoder.tokenizers import ByteTokenizer
        from decoder.training_session import evaluate_split, write_run_metrics, upload_run

        def cell_with(argument):
            tree = ast.parse((Path(__file__).parents[1] / 'notebook.py').read_text())
            cell = copy.deepcopy(next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and argument in [a.arg for a in node.args.args]))
            cell.decorator_list = []
            namespace = {}
            exec(compile(ast.Module(body=[cell], type_ignores=[]), 'notebook.py', 'exec'), namespace)
            return namespace['_']

        fixture = ResumeTests()
        model = fixture.make_decoder()
        model.GPT_CONFIG['vocab_size'] = 257
        model.reset_weights()
        model.train(*fixture.loaders(), 1, max_updates=1)
        raw = datasets.Dataset.from_dict({'text': ['Hi', 'Ok']})
        tokenizer = ByteTokenizer()
        spec = dict(repo='test-source', config=None, split='train', revision='fixed',
                    language='English', row_count=2, text_column='text')
        model.checkpoint_metadata = {'test': spec, 'bpb_eval': {'rows': 1}}
        recipe = dict(dataset=dict(repo='train-source', config='train-cfg', split='train', revision='fixed'),
                      source_range=dict(start_row=0, row_count=2),
                      validation=spec, packing=dict(context_length=3, eot_id=256),
                      loading=dict(validation_batch_size=2))
        fake_mo = Mock()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kwargs = dict(CausalLMCollator=CausalLMCollator, DataLoader=DataLoader,
                cache_root=root, check_split_overlap=Mock(),
                checkpoint_path=str(root / 'model.pth'), code_revision='code-sha',
                evaluate_split=evaluate_split, hf_api=Mock(),
                load_cached_source=Mock(return_value=raw),
                metrics_path=str(root / 'metrics.json'), mo=fake_mo, model=model,
                pack_dataset=pack_dataset, recipe=recipe, run_id='date-time-UTC', tokenizer=tokenizer,
                val_data=raw, val_loader=fixture.loaders()[1], write_run_metrics=write_run_metrics)
            with patch('datasets.load_dataset', side_effect=AssertionError('Use the shared source cache')):
                report, = cell_with('evaluate_split')(**kwargs)
            self.assertEqual(report['status'], 'evaluated')
            self.assertIn('validation', report['summary'])
            self.assertIn('test', report['summary'])
            self.assertGreater(report['summary']['test']['evaluated_tokens'], 0)
            saved = torch.load(root / 'model.pth', weights_only=True)
            self.assertEqual(saved['training_state']['evaluation_history'][-1]['split'], 'test')
            api = Mock()
            cell_with('upload_run')(report, [], fake_mo, root, 'date-time-UTC',
                                    {'upload_repo': 'owner/model'}, api, upload_run)
            self.assertEqual(api.upload_folder.call_count, 1)
