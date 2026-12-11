import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from decoder.checkpoint import epoch_is_complete
from decoder.experiments import checkpoint_summary
from decoder.sampling import ResumableBatchSampler
from decoder.training_session import continuation_checkpoint
from tests import test_resume


class ContinuationSetupTests(unittest.TestCase):
    def make_decoder(self):
        return test_resume.ResumeTests().make_decoder()

    def loaders(self):
        return test_resume.ResumeTests().loaders()

    def test_schedule_extension_keeps_clipping_moments_cursor_rng_and_current_lr(self):
        model = self.make_decoder()
        options = test_resume.ResumeTests().options('adamw')
        model.train(*self.loaders(), **options, max_updates=2)
        with tempfile.TemporaryDirectory() as directory:
            parent = model.save_checkpoint(Path(directory)/'parent')
            digest = hashlib.sha256(Path(parent).read_bytes()).hexdigest()
            saved = torch.load(parent, weights_only=True)
            before_clip = saved['training_state']['adaptive_clipping']
            before_lr = saved['optimizer_state_dict']['param_groups'][0]['lr']
            current_tokens = saved['training_state']['scored_tokens']
            branch = Path(directory)/'continuation.pth'
            continuation_checkpoint(parent, branch, sustain_tokens=10, cooldown_tokens=20,
                                    min_lr_ratio=.2, parent_reference={'filename': 'parent'})
            payload = torch.load(branch, weights_only=True)
            self.assertEqual(payload['training_state']['adaptive_clipping'], before_clip)
            self.assertEqual(payload['training_config']['adaptive_clip'], saved['training_config']['adaptive_clip'])
            self.assertEqual(payload['training_state']['warmup']['peak_lrs'], [before_lr])
            self.assertEqual(payload['training_config']['lr_sustain_tokens'], current_tokens+10)
            self.assertEqual(payload['training_config']['decay_tokens'], current_tokens+30)
            torch.testing.assert_close(payload['rng_state']['torch_cpu'], saved['rng_state']['torch_cpu'])
            self.assertEqual(payload['training_state']['batches_consumed_epoch'],
                             saved['training_state']['batches_consumed_epoch'])
            for key, state in saved['optimizer_state_dict']['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, payload['optimizer_state_dict']['state'][key][name])
            restored = self.make_decoder()
            restored.resume(branch, *self.loaders(), max_updates=1)
            self.assertEqual(restored.training_history[-1]['learning_rates'], [before_lr])
            expected_baseline = sum(before_clip['norms']) / len(before_clip['norms'])
            self.assertEqual(restored.training_history[-1]['clip_baseline'], expected_baseline)
            self.assertEqual(restored.training_state['adaptive_clipping']['updates'], before_clip['updates']+1)
            self.assertEqual(hashlib.sha256(Path(parent).read_bytes()).hexdigest(), digest)
            summary = checkpoint_summary(branch)
            self.assertEqual(summary['clipping'], before_clip)
            self.assertEqual(summary['current_learning_rates'], [before_lr])

    def test_token_budget_stops_after_atomic_group_and_continues_cumulative_progress(self):
        model = self.make_decoder()
        model.train(*self.loaders(), num_epochs=2, accumulation_steps=2, max_tokens=1)
        first = model.training_state['scored_tokens']
        updates = model.training_state['updates']
        self.assertGreaterEqual(first, 1)
        self.assertTrue(model.training_state['checkpoint_safe'])
        with tempfile.TemporaryDirectory() as directory:
            path = model.save_checkpoint(Path(directory)/'partial')
            restored = self.make_decoder()
            restored.resume(path, *self.loaders(), max_tokens=1)
            self.assertGreaterEqual(restored.training_state['scored_tokens'], first+1)
            self.assertEqual(restored.training_state['updates'], updates+1)

    def test_hold_policy_preserves_current_lr_and_new_data_preserves_clipping(self):
        model = self.make_decoder()
        model.train(*self.loaders(), num_epochs=1, warmup_tokens=100,
                    adaptive_clip=True, clip_window=3, clip_min_history=1)
        with tempfile.TemporaryDirectory() as directory:
            parent = model.save_checkpoint(Path(directory)/'complete')
            before = torch.load(parent, weights_only=True)
            current = before['optimizer_state_dict']['param_groups'][0]['lr']
            modified = Path(directory)/'hold.pth'
            continuation_checkpoint(parent, modified, cooldown_tokens=0)
            restored = self.make_decoder()
            new_data = TensorDataset(torch.tensor([[1, 2, 3], [2, 3, 4]]),
                                     torch.tensor([[2, 3, 4], [3, 4, 5]]))
            train = DataLoader(new_data, batch_sampler=ResumableBatchSampler(new_data, 1))
            restored.resume(modified, train, self.loaders()[1], new_data=True, max_updates=1)
            self.assertEqual(restored.training_history[-1]['learning_rates'], [current])
            self.assertEqual(restored.training_state['lr_schedule']['lr_decay'], 'constant')
            self.assertEqual(restored.training_state['adaptive_clipping']['updates'],
                             before['training_state']['adaptive_clipping']['updates']+1)

    def test_last_batch_snapshot_is_recognized_even_before_epoch_footer(self):
        state = dict(epoch_complete=False, checkpoint_safe=True,
                     sampler_state=dict(dataset_length=5, batch_size=2, drop_last=False, position=5))
        self.assertTrue(epoch_is_complete(state))
        state['checkpoint_safe'] = False
        self.assertFalse(epoch_is_complete(state))

    def test_invalid_budget_rejected_and_parent_cannot_be_overwritten(self):
        model = self.make_decoder()
        model.train(*self.loaders(), 1, max_updates=1)
        with tempfile.TemporaryDirectory() as directory:
            parent = model.save_checkpoint(Path(directory)/'parent')
            with self.assertRaises(ValueError):
                continuation_checkpoint(parent, parent)
            for value in (0, -1, True, 1.5):
                with self.assertRaisesRegex(ValueError, 'max_tokens'):
                    self.make_decoder().resume(parent, *self.loaders(), max_tokens=value)

    def test_notebook_forwards_resume_budget_without_fresh_hyperparameters(self):
        import ast
        import copy
        import datetime
        from types import SimpleNamespace
        from unittest.mock import Mock
        node = next(node for node in ast.parse((Path(__file__).parents[1]/'notebook.py').read_text()).body
            if isinstance(node, ast.FunctionDef) and 'AutomaticCheckpointer' in [arg.arg for arg in node.args.args])
        node = copy.deepcopy(node)
        node.decorator_list = []
        namespace = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'notebook.py', 'exec'), namespace)
        model = SimpleNamespace(training_state=None, resume=Mock(return_value=tuple(range(8))))
        class Packed:
            _fingerprint = 'packed'
            def __len__(self): return 3
        class Validation:
            def __getitem__(self, key): return {'text': ['hello']}
        with tempfile.TemporaryDirectory() as directory:
            plan = dict(config={}, model_path='parent.pth', new_data=False, output_dir=directory,
                upload_repo='owner/model', resume_epoch_target=1,
                parent_reference=dict(repo='owner/model', revision='abc', filename='parent/model.pth'),
                continuation=dict(max_tokens=100, max_updates=2, schedule='Keep saved schedule'),
                checkpointing=dict(every_evals=100, keep_recovery=3, upload=False, lr_milestones=True))
            args = dict(AutomaticCheckpointer=Mock(), Decoder=Mock(return_value=model), Path=Path,
                code_revision='revision', continuation_checkpoint=Mock(), datetime=datetime,
                deepcopy=copy.deepcopy, fa4=SimpleNamespace(flash_attn_func=None), hf_api=Mock(),
                mo=Mock(), prepared_scored_tokens=99,
                recipe={'source_range': {'start_row': 0, 'row_count': 3}, 'validation': {'text_column': 'text'}},
                run_plan=plan, tokenized_train=Packed(), tokenizer=Mock(), train_data=[1, 2, 3],
                train_loader=Mock(), val_data=Validation(), val_loader=Mock(), write_run_metrics=Mock())
            namespace['_'](**args)
            options = model.resume.call_args.kwargs
            self.assertEqual(options['max_tokens'], 100)
            self.assertEqual(options['max_updates'], 2)
            self.assertNotIn('learning_rate', options)
            self.assertNotIn('clip_multiplier', options)
            self.assertNotIn('tokenizer', options)
