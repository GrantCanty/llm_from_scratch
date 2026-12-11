"""Evaluation-triggered full checkpoints, independent of the LR schedule."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from numbers import Integral
from pathlib import Path
import shutil
import json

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
        self._executor = None
        self._uploads = {}
        self.milestone_references = {}

    def inherit_milestones(self, api, parent):
        """Reference existing milestones from the selected parent run, never other runs."""
        repo, revision = parent['repo'], parent['revision']
        files = set(api.list_repo_files(repo_id=repo, repo_type='model', revision=revision))
        filename = parent['filename']
        root = filename.split('/checkpoints/')[0] if '/checkpoints/' in filename else str(Path(filename).parent)
        prefix = '' if root == '.' else root + '/'
        references = deepcopy(self.metadata.get('milestone_references', {}))
        # Validate inherited references too: an absent file must not suppress a save.
        valid = {}
        for reason, ref in references.items():
            available = files if (ref['repo'], ref['revision']) == (repo, revision) else set(
                api.list_repo_files(repo_id=ref['repo'], repo_type='model', revision=ref['revision']))
            if ref['filename'] in available:
                valid[reason] = ref
        for path in sorted(files):
            if not path.startswith(prefix + 'checkpoints/') or not path.endswith('/model.pth'):
                continue
            name = path[len(prefix + 'checkpoints/'):].split('/')[0]
            for reason in ('first_peak', 'last_peak', 'first_cooldown', 'first_floor'):
                if name.startswith(reason + '_eval_'):
                    valid[reason] = dict(repo=repo, revision=revision, filename=path)
        self.milestone_references = valid
        self.metadata['milestone_references'] = deepcopy(valid)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / 'milestone_references.json').write_text(
            json.dumps(dict(parent=parent, milestones=valid), indent=2) + '\n')

    def _collect_uploads(self, decoder, *, wait=False):
        # Only the training/notebook thread mutates checkpoint state. The upload
        # worker receives immutable file paths and never reads model tensors.
        pending = (getattr(decoder, 'training_state', None) or {}).get('automatic_checkpointing', {}).get('pending_uploads', [])
        for name, future in list(self._uploads.items()):
            if not wait and not future.done():
                continue
            try:
                future.result()
            except Exception as exc:
                response = getattr(exc, 'response', None)
                status = getattr(response, 'status_code', None)
                details = dict(error_type=type(exc).__name__, message=str(exc),
                               http_status=status, request_id=getattr(exc, 'request_id', None),
                               server_message=getattr(exc, 'server_message', None),
                               repo=self.repo_id, path_in_repo=f'{self.run_id}/checkpoints/{name}')
                folder = self.directory / 'checkpoints' / name
                print(f"Checkpoint upload failed ({type(exc).__name__}"
                      f"{f', HTTP {status}' if status is not None else ''}): {exc}"
                      f"; local snapshot retained at {folder}")
                if details['server_message'] and details['server_message'] not in str(exc):
                    print(f"Hub server message: {details['server_message']}")
                if details['request_id']:
                    print(f"Hub request ID: {details['request_id']}")
                try:
                    (folder / 'upload_error.json').write_text(json.dumps(details, indent=2) + '\n')
                except OSError as log_error:
                    print(f'Could not write upload_error.json: {log_error}')
            else:
                pending[:] = [item for item in pending
                              if not (item['run_id'] == self.run_id and item['name'] == name)]
            del self._uploads[name]

    def _prune_recoveries(self, decoder):
        state = (getattr(decoder, 'training_state', None) or {}).get('automatic_checkpointing', {})
        saved = state.get('saved', [])
        pending = {item['name'] for item in state.get('pending_uploads', [])
                   if item['run_id'] == self.run_id}
        recoveries = [row for row in saved if row['run_id'] == self.run_id and row['kind'] == 'recovery']
        expired = [row for row in recoveries[:-self.keep_recovery] if row['name'] not in pending]
        for old in expired:
            folder = self.directory / 'checkpoints' / old['name']
            if folder.parent.resolve() == (self.directory / 'checkpoints').resolve() and folder.is_dir():
                shutil.rmtree(folder)
        state['saved'] = [row for row in saved if row not in expired]

    def flush_uploads(self, decoder, *, wait=False):
        """Queue retries without blocking; wait=True drains the queue at session end."""
        if self.api is None:
            self._prune_recoveries(decoder)
            return
        self._collect_uploads(decoder)
        pending = (getattr(decoder, 'training_state', None) or {}).get('automatic_checkpointing', {}).get('pending_uploads', [])
        for item in list(pending):
            if item['run_id'] != self.run_id or item['name'] in self._uploads:
                continue
            name = item['name']
            if Path(name).name != name or name in ('.', '..'):
                raise ValueError('Invalid automatic checkpoint folder name')
            folder = self.directory / 'checkpoints' / name
            if self._executor is None:
                # Serialize Hub commits and bound simultaneous uploads to one.
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-upload')
            self._uploads[name] = self._executor.submit(
                self.api.upload_folder,
                repo_id=self.repo_id, repo_type='model', folder_path=str(folder),
                path_in_repo=f'{self.run_id}/checkpoints/{name}',
                allow_patterns=['model.pth', 'metrics.json'],
                commit_message=f'Automatic checkpoint {self.run_id}/{name}',
            )
        if wait:
            self._collect_uploads(decoder, wait=True)
        self._prune_recoveries(decoder)

    def close(self, decoder):
        """Wait for background uploads and release the worker, even after training fails."""
        try:
            self.flush_uploads(decoder, wait=True)
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def __call__(self, decoder, event):
        state = decoder.training_state.setdefault('automatic_checkpointing', {})
        self._collect_uploads(decoder)
        periodic = (self.every_evals > 0 and event['evaluation'] % self.every_evals == 0
                    and state.get('last_recovery_evaluation') != event['evaluation'])
        milestones = [reason for reason in event['reasons'] if reason in ('first_peak', 'last_peak', 'first_cooldown', 'first_floor')
                      and reason not in self.milestone_references]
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
        state['saved'] = saved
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
