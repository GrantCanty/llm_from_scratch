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
