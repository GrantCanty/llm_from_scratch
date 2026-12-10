"""Evaluation-triggered full checkpoints, independent of the LR schedule."""
from copy import deepcopy
from numbers import Integral
from pathlib import Path
import shutil

from .training_session import write_run_metrics


class AutomaticCheckpointer:
    def __init__(self, directory, *, run_id, every_evals=100, keep_recovery=3,
                 metadata=None, code_revision=None, api=None, repo_id=None):
        for name, value, minimum in (('every_evals', every_evals, 0), ('keep_recovery', keep_recovery, 1)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if api is not None and not repo_id:
            raise ValueError('Provide repo_id for automatic checkpoint uploads')
        self.directory = Path(directory)
        self.run_id = run_id
        self.every_evals, self.keep_recovery = every_evals, keep_recovery
        self.metadata, self.code_revision = deepcopy(metadata or {}), code_revision
        self.api, self.repo_id = api, repo_id

    def flush_uploads(self, decoder):
        """Best-effort retry of locally saved snapshots; upload errors don't abort training."""
        state = decoder.training_state.get('automatic_checkpointing', {})
        pending = state.get('pending_uploads', [])
        if self.api is None:
            return
        for item in list(pending):
            if item['run_id'] != self.run_id:
                continue
            name = item['name']
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError('Invalid automatic checkpoint folder name')
            folder = self.directory / 'checkpoints' / name
            try:
                self.api.upload_folder(
                    repo_id=self.repo_id, repo_type='model', folder_path=str(folder),
                    path_in_repo=f"{self.run_id}/checkpoints/{item['name']}",
                    allow_patterns=['model.pth', 'metrics.json'],
                    commit_message=f"Automatic checkpoint {self.run_id}/{item['name']}",
                )
            except Exception as exc:
                print(f'Checkpoint upload failed ({type(exc).__name__}); local snapshot retained at {folder}')
            else:
                pending.remove(item)

    def __call__(self, decoder, event):
        state = decoder.training_state.setdefault('automatic_checkpointing', {})
        periodic = (self.every_evals > 0 and event['evaluation'] % self.every_evals == 0
                    and state.get('last_recovery_evaluation') != event['evaluation'])
        milestones = [reason for reason in event['reasons'] if reason in ('first_peak', 'last_peak', 'first_cooldown')]
        if not milestones and not periodic:
            return
        before = deepcopy(state)
        kind = milestones[0] if milestones else 'recovery'
        name = f"{kind}_eval_{event['evaluation']:06d}_update_{event['update']:08d}"
        folder = self.directory / 'checkpoints' / name
        item = dict(run_id=self.run_id, name=name, kind=kind, **event)
        existing = state.get('saved', [])
        if any(row['run_id'] == self.run_id and row['name'] == name for row in existing):
            return
        state.update(every_evals=self.every_evals, keep_recovery=self.keep_recovery)
        if periodic:
            state['last_recovery_evaluation'] = event['evaluation']
        saved = [*existing, item]
        recoveries = [row for row in saved if row['run_id'] == self.run_id and row['kind'] == 'recovery']
        expired = recoveries[:-self.keep_recovery]
        # Never discard a recovery snapshot while its upload is still pending.
        pending_names = {row['name'] for row in state.get('pending_uploads', [])}
        expired = [row for row in expired if row['name'] not in pending_names]
        state['saved'] = [row for row in saved if row not in expired]
        state.setdefault('pending_uploads', [])
        if self.api is not None:
            state['pending_uploads'].append({'run_id': self.run_id, 'name': name})
        decoder.checkpoint_metadata.update(deepcopy(self.metadata))
        folder.mkdir(parents=True, exist_ok=True)
        try:
            decoder.save_checkpoint(folder / 'model.pth')
            write_run_metrics(decoder, folder / 'metrics.json', run_id=f'{self.run_id}/checkpoints/{name}',
                              status='automatic_checkpoint', code_revision=self.code_revision)
        except BaseException:
            state.clear()
            state.update(before)
            raise
        print(f"Automatic checkpoint: {folder} ({', '.join(milestones) if milestones else 'recovery'})")
        self.flush_uploads(decoder)
        for old in expired:
            old_folder = self.directory / 'checkpoints' / old['name']
            if old_folder.parent.resolve() == (self.directory / 'checkpoints').resolve() and old_folder.is_dir():
                shutil.rmtree(old_folder)
