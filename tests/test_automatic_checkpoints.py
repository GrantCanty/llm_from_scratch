import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from decoder.automatic_checkpoints import AutomaticCheckpointer
from decoder.sampling import ResumableBatchSampler
from tests import test_resume


class AutomaticCheckpointTests(unittest.TestCase):
    def test_existing_remote_milestone_is_referenced_without_saving(self):
        api = Mock()
        api.list_repo_files.return_value = [
            'parent/checkpoints/first_peak_eval_000001_update_00000001/model.pth',
            'unrelated/checkpoints/last_peak_eval_000002_update_00000002/model.pth']
        with tempfile.TemporaryDirectory() as directory:
            writer = AutomaticCheckpointer(directory, run_id='continued', every_evals=0)
            writer.inherit_milestones(api, dict(repo='owner/model', revision='abc', filename='parent/model.pth'))
            decoder = Mock()
            decoder.training_state = {}
            writer(decoder, dict(reasons=['first_peak'], evaluation=1, update=1))
            decoder.save_checkpoint.assert_not_called()
            refs = json.loads((Path(directory) / 'milestone_references.json').read_text())
            self.assertEqual(set(refs['milestones']), {'first_peak'})
            self.assertEqual(refs['milestones']['first_peak']['revision'], 'abc')
            self.assertFalse((Path(directory) / 'checkpoints').exists())

    def test_upload_error_logs_http_status_message_and_request_id(self):
        from concurrent.futures import Future
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            writer = AutomaticCheckpointer(directory, run_id='run', repo_id='owner/model')
            folder = Path(directory) / 'checkpoints' / 'recovery'
            folder.mkdir(parents=True)
            error = RuntimeError('Invalid commit payload')
            error.response = SimpleNamespace(status_code=400)
            error.request_id = 'request-123'
            error.server_message = 'Too many files'
            future = Future()
            future.set_exception(error)
            writer._uploads['recovery'] = future
            decoder = Mock(training_state={'automatic_checkpointing': {
                'pending_uploads': [{'run_id': 'run', 'name': 'recovery'}]}})
            output = StringIO()
            with redirect_stdout(output):
                writer._collect_uploads(decoder)
            self.assertIn('HTTP 400', output.getvalue())
            self.assertIn('Invalid commit payload', output.getvalue())
            self.assertIn('request-123', output.getvalue())
            details = json.loads((folder / 'upload_error.json').read_text())
            self.assertEqual(details['server_message'], 'Too many files')
            self.assertEqual(details['http_status'], 400)
            self.assertEqual(len(decoder.training_state['automatic_checkpointing']['pending_uploads']), 1)

    def make_decoder(self):
        return test_resume.ResumeTests().make_decoder()

    def loaders(self, counts=None, resumable=True):
        counts = counts or [3] * 10
        inputs = torch.tensor([[1, 2, 3]] * len(counts))
        targets = torch.tensor([[2, 3, 4][:count] + [-100] * (3-count) for count in counts])
        data = TensorDataset(inputs, targets)
        if resumable:
            train = DataLoader(data, batch_sampler=ResumableBatchSampler(data, 1, shuffle=False),
                               generator=torch.Generator().manual_seed(7))
        else:
            train = DataLoader(data, batch_size=1, shuffle=True,
                               generator=torch.Generator().manual_seed(7))
        val = DataLoader(data, batch_size=2, shuffle=False)
        return train, val

    def options(self):
        return dict(num_epochs=1, eval_freq=4, eval_iter=1, drop_rate=.2,
                    warmup_steps=2, lr_sustain_steps=3, lr_decay='cosine', decay_steps=9)

    def test_first_and_last_peak_saved_exactly_and_duplicate_evaluation_is_reused(self):
        decoder = self.make_decoder()
        with tempfile.TemporaryDirectory() as directory:
            writer = AutomaticCheckpointer(directory, run_id='run', every_evals=2,
                metadata={'source_range': {'start_row': 20, 'row_count': 10}})
            decoder.train(*self.loaders(), **self.options(), on_evaluation=writer, checkpoint_lr_milestones=True)
            folders = list((Path(directory) / 'checkpoints').iterdir())
            first = next(folder for folder in folders if folder.name.startswith('first_peak'))
            last = next(folder for folder in folders if folder.name.startswith('last_peak'))
            cooldown = next(folder for folder in folders if folder.name.startswith('first_cooldown'))
            cooldown_payload = torch.load(cooldown / 'model.pth', weights_only=True)
            self.assertEqual(cooldown_payload['training_state']['updates'], 6)
            self.assertLess(cooldown_payload['training_history'][-1]['lr_factor'], 1.)
            floor = next(folder for folder in folders if folder.name.startswith('first_floor'))
            floor_payload = torch.load(floor / 'model.pth', weights_only=True)
            self.assertEqual(floor_payload['training_state']['updates'], 9)
            self.assertEqual(floor_payload['training_history'][-1]['lr_factor'], .1)
            a = torch.load(first / 'model.pth', weights_only=True)
            b = torch.load(last / 'model.pth', weights_only=True)
            self.assertEqual(a['training_state']['updates'], 2)
            self.assertEqual(b['training_state']['updates'], 5)
            self.assertEqual(b['training_state']['batches_consumed_epoch'], 5)
            self.assertEqual(b['training_state']['sampler_state']['position'], 5)
            self.assertEqual(a['metadata']['source_range']['start_row'], 20)
            self.assertEqual(b['training_history'][-1]['lr_factor'], 1.)
            # Update 5 was a regular evaluation: the pre-cooldown save reuses it.
            updates = [record['update'] for record in decoder.evaluation_history]
            self.assertEqual(updates.count(5), 1)
            metrics = json.loads((last / 'metrics.json').read_text())
            self.assertEqual(metrics['progress']['updates'], 5)
            self.assertEqual(metrics['summary']['validation']['loss'], b['training_results'][2][-1])

    def test_peak_checkpoints_resume_identically_to_the_uninterrupted_run(self):
        for resumable in (True, False):
            with self.subTest(resumable=resumable), tempfile.TemporaryDirectory() as directory:
                baseline = self.make_decoder()
                writer = AutomaticCheckpointer(directory, run_id='run', every_evals=0)
                baseline.train(*self.loaders(resumable=resumable), **self.options(),
                               on_evaluation=writer, checkpoint_lr_milestones=True)
                paths = list((Path(directory) / 'checkpoints').glob('*/model.pth'))
                for path in paths:
                    restored = self.make_decoder()
                    restored.resume(path, *self.loaders(resumable=resumable),
                                    on_evaluation=Mock(), checkpoint_lr_milestones=True)
                    for key, value in baseline.decoder_model.state_dict().items():
                        torch.testing.assert_close(value, restored.decoder_model.state_dict()[key], rtol=0, atol=0)
                    self.assertEqual(baseline.training_state['updates'], restored.training_state['updates'])
                    self.assertEqual(baseline.training_results[0], restored.training_results[0])
                    self.assertEqual(baseline.training_results[2], restored.training_results[2])

    def test_token_boundary_uses_actual_counts_and_not_a_prediction_of_future_tokens(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_decoder()
            options = dict(num_epochs=1, warmup_tokens=4, lr_sustain_tokens=5,
                           lr_decay='cosine', decay_tokens=18, eval_freq=100, eval_iter=1)
            model.train(*self.loaders([3, 3, 2, 3, 3]), **options,
                        on_evaluation=AutomaticCheckpointer(directory, run_id='run', every_evals=0),
                        checkpoint_lr_milestones=True)
            first = next((Path(directory)/'checkpoints').glob('first_peak*/model.pth'))
            last = next((Path(directory)/'checkpoints').glob('last_peak*/model.pth'))
            self.assertEqual(torch.load(first, weights_only=True)['training_state']['scored_tokens'], 6)
            self.assertEqual(torch.load(last, weights_only=True)['training_state']['scored_tokens'], 8)

    def test_periodic_counter_continues_across_resume_and_retention_only_prunes_recoveries(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = AutomaticCheckpointer(directory, run_id='run', every_evals=2, keep_recovery=1)
            model = self.make_decoder()
            options = self.options() | {'eval_freq': 1}
            model.train(*self.loaders(), **options, max_updates=4,
                        on_evaluation=writer, checkpoint_lr_milestones=True)
            middle = model.save_checkpoint(Path(directory) / 'middle')
            restored = self.make_decoder()
            restored.resume(middle, *self.loaders(), on_evaluation=writer, checkpoint_lr_milestones=True)
            folders = list((Path(directory)/'checkpoints').iterdir())
            self.assertEqual(sum(folder.name.startswith('recovery') for folder in folders), 1)
            self.assertEqual(sum(folder.name.startswith('first_peak') for folder in folders), 1)
            self.assertEqual(sum(folder.name.startswith('last_peak') for folder in folders), 1)
            self.assertEqual(restored.training_state['evaluation_count'], 10)
            self.assertEqual(restored.training_state['automatic_checkpointing']['last_recovery_evaluation'], 10)

    def test_upload_failure_retains_local_snapshot_and_later_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            api = Mock()
            api.upload_folder.side_effect = ConnectionError('offline')
            writer = AutomaticCheckpointer(directory, run_id='timestamp', every_evals=1,
                                           api=api, repo_id='owner/model')
            model = self.make_decoder()
            model.train(*self.loaders(), 1, max_updates=1, on_evaluation=writer)
            writer.flush_uploads(model, wait=True)
            self.assertTrue(list((Path(directory)/'checkpoints').glob('*/model.pth')))
            self.assertEqual(len(model.training_state['automatic_checkpointing']['pending_uploads']), 1)
            api.upload_folder.side_effect = None
            writer.close(model)
            self.assertEqual(model.training_state['automatic_checkpointing']['pending_uploads'], [])
            self.assertTrue(api.upload_folder.call_args.kwargs['path_in_repo'].startswith('timestamp/checkpoints/'))

    def test_disabled_policies_do_not_save_and_no_plateau_does_not_invent_peak(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_decoder()
            model.train(*self.loaders([3]*3), 1, warmup_tokens=4, lr_decay='cosine', decay_tokens=18,
                on_evaluation=AutomaticCheckpointer(directory, run_id='run', every_evals=0),
                checkpoint_lr_milestones=True)
            snapshots = list((Path(directory)/'checkpoints').iterdir())
            self.assertEqual(len(snapshots), 1)
            self.assertTrue(snapshots[0].name.startswith('first_cooldown'))
        for value in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                AutomaticCheckpointer('/tmp/unused', run_id='run', every_evals=value)

    def test_enabling_milestones_on_manual_peak_checkpoint_saves_before_next_update(self):
        with tempfile.TemporaryDirectory() as directory:
            paused = self.make_decoder()
            options = self.options() | {'eval_freq': 100}
            paused.train(*self.loaders(), **options, max_updates=5)
            checkpoint = paused.save_checkpoint(Path(directory) / 'manual')
            restored = self.make_decoder()
            restored.resume(checkpoint, *self.loaders(), checkpoint_lr_milestones=True,
                on_evaluation=AutomaticCheckpointer(directory, run_id='run', every_evals=0))
            last = next((Path(directory)/'checkpoints').glob('last_peak*/model.pth'))
            cooldown = next((Path(directory)/'checkpoints').glob('first_cooldown*/model.pth'))
            self.assertEqual(torch.load(last, weights_only=True)['training_state']['updates'], 5)
            self.assertEqual(torch.load(cooldown, weights_only=True)['training_state']['updates'], 6)

    def test_disk_save_failure_leaves_safe_progress_and_does_not_mark_milestone_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.make_decoder()
            writer = AutomaticCheckpointer(directory, run_id='run', every_evals=0)
            with patch.object(model, 'save_checkpoint', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError):
                    model.train(*self.loaders(), **self.options(), on_evaluation=writer,
                                checkpoint_lr_milestones=True)
            self.assertTrue(model.training_state['checkpoint_safe'])
            self.assertEqual(model.training_state['updates'], 2)
            self.assertNotIn('first_peak', model.training_state['lr_checkpoint_updates'])
            self.assertEqual(model.training_state['automatic_checkpointing'], {})
            model.save_checkpoint(Path(directory) / 'fallback')

    def test_pre_cooldown_snapshot_excludes_pending_accumulation_and_empty_batches(self):
        counts = [3, 0, 2, 3, 1, 0, 3, 2, 3, 3]
        with tempfile.TemporaryDirectory() as directory:
            baseline = self.make_decoder()
            writer = AutomaticCheckpointer(directory, run_id='run', every_evals=0)
            baseline.train(*self.loaders(counts), num_epochs=1, warmup_steps=1,
                lr_sustain_steps=1, lr_decay='cosine', decay_steps=5, eval_freq=100, eval_iter=1,
                accumulation_steps=2, on_evaluation=writer, checkpoint_lr_milestones=True)
            last = next((Path(directory)/'checkpoints').glob('last_peak*/model.pth'))
            state = torch.load(last, weights_only=True)['training_state']
            self.assertEqual(state['updates'], 2)
            self.assertEqual(state['batches_consumed_epoch'], 5)
            self.assertEqual(state['sampler_state']['position'], 5)
            self.assertEqual(state['microbatches_seen'], 4)
            restored = self.make_decoder()
            restored.resume(last, *self.loaders(counts), on_evaluation=Mock(),
                            checkpoint_lr_milestones=True)
            for key, value in baseline.decoder_model.state_dict().items():
                torch.testing.assert_close(value, restored.decoder_model.state_dict()[key], rtol=0, atol=0)

    def test_slow_upload_does_not_block_training_or_delete_in_flight_files(self):
        import threading
        started = threading.Event()
        release = threading.Event()
        with tempfile.TemporaryDirectory() as directory:
            def upload(**kwargs):
                folder = Path(kwargs['folder_path'])
                before = (folder / 'model.pth').read_bytes()
                started.set()
                if not release.wait(5):
                    raise TimeoutError('Background upload was not released by the test')
                self.assertEqual((folder / 'model.pth').read_bytes(), before)
                self.assertTrue((folder / 'metrics.json').exists())

            api = Mock()
            api.upload_folder.side_effect = upload
            writer = AutomaticCheckpointer(directory, run_id='run', every_evals=1,
                keep_recovery=1, api=api, repo_id='owner/model')
            model = self.make_decoder()
            try:
                model.train(*self.loaders(), 1, max_updates=4, eval_freq=1, on_evaluation=writer)
                self.assertTrue(started.wait(1))
                self.assertEqual(model.training_state['updates'], 4)
                # The first upload is still blocked, but all four updates and
                # local snapshots have completed. Retention protects each file.
                self.assertFalse(release.is_set())
                self.assertEqual(len(model.training_state['automatic_checkpointing']['pending_uploads']), 4)
                self.assertEqual(len(list((Path(directory)/'checkpoints').iterdir())), 4)
            finally:
                release.set()
                writer.close(model)
            self.assertEqual(api.upload_folder.call_count, 4)
            self.assertEqual(model.training_state['automatic_checkpointing']['pending_uploads'], [])
            self.assertEqual(len(list((Path(directory)/'checkpoints').iterdir())), 1)
            self.assertIsNone(writer._executor)
