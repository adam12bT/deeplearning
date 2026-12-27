"""Run history read from the private Hugging Face run repo (the permanent record)."""
from datetime import datetime, timezone
import json
import threading
import time

ACTIVE = ('queued', 'running')


def parse_time(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return None


def derive(pipeline, config, now, launch=None):
    """Display state (queued/running/finished/failed) plus a reason for failures.

    A run that stopped reporting (Kaggle session killed, quota, crash) is shown
    as failed with an explanation; it can be resumed from its last checkpoint.
    """
    state = pipeline.get('state', 'unknown')
    updated = parse_time(pipeline.get('updated_utc'))
    age = now - updated if updated else None
    if state == 'queued':
        if launch and launch.get('conclusion') in ('failure', 'cancelled', 'timed_out', 'startup_failure'):
            return 'failed', 'The GitHub launch workflow failed before Kaggle started. Open it on GitHub for details.', False
        if age is not None and age > config['queued_timeout_seconds']:
            wait = config['queued_timeout_seconds']
            wait = f'{wait // 3600} hours' if wait >= 7200 else f'{wait // 60} minutes'
            return ('failed', f'Kaggle did not start this run within {wait}. Its GPU queue may be very long, or your '
                              'weekly GPU quota is used up (kaggle.com > Settings).', False)
        return 'queued', None, False
    if state in ('starting', 'running'):
        if age is not None and age > config['stale_after_seconds']:
            return ('failed', f'No update for {int(age // 60)} minutes: the Kaggle session probably stopped '
                              '(time limit, quota or crash). You can resume from the last saved epoch.', True)
        return 'running', None, False
    if state == 'failed':
        error = pipeline.get('error') or {}
        return 'failed', f"{error.get('stage', 'unknown step')}: {error.get('message', 'no reason recorded')}", False
    if state == 'finished': return 'finished', None, False
    return state, None, False


class RunReader:
    def __init__(self, repo_id, token, config, api=None, clock=time.time, tree_ttl=10.):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.repo_id = repo_id; self.token = token; self.config = config; self.api = api
        self.clock = clock; self.tree_ttl = tree_ttl
        self._tree = {}; self._tree_at = 0.; self._cache = {}; self._lock = threading.Lock()
        self.launch_status = lambda run_id: None   # set by the runtime when GitHub is configured

    def tree(self, refresh=False):
        """{path: blob id} for every file under runs/, cached for a few seconds."""
        with self._lock:
            if refresh or self.clock() - self._tree_at > self.tree_ttl:
                try:
                    entries = self.api.list_repo_tree(self.repo_id, path_in_repo='runs', recursive=True,
                                                      repo_type='model')
                    self._tree = {e.path: getattr(e, 'blob_id', None) for e in entries if hasattr(e, 'blob_id')}
                except Exception as error:
                    if 'not found' not in str(error).lower() and '404' not in str(error): raise
                    self._tree = {}
                self._tree_at = self.clock()
            return dict(self._tree)

    def read_bytes(self, path):
        oid = self.tree().get(path)
        if oid is None: return None
        key = (path, oid)
        if key not in self._cache:
            from huggingface_hub import hf_hub_download
            local = hf_hub_download(self.repo_id, path, repo_type='model', token=self.token)
            with open(local, 'rb') as stream: self._cache[key] = stream.read()
        return self._cache[key]

    def read_json(self, run_id, name):
        data = self.read_bytes(f'runs/{run_id}/{name}')
        return json.loads(data) if data is not None else None

    def run_ids(self):
        return sorted({p.split('/')[1] for p in self.tree() if p.endswith('/pipeline.json')}, reverse=True)

    def summary(self, run_id, with_history=False):
        pipeline = self.read_json(run_id, 'pipeline.json') or {}
        config = self.read_json(run_id, 'run_config.json') or {}
        history = self.read_json(run_id, 'history.json') or []
        files = [p.split('/', 2)[2] for p in self.tree() if p.startswith(f'runs/{run_id}/')]
        launch = self.launch_status(run_id) if pipeline.get('state') == 'queued' else None
        state, reason, stalled = derive(pipeline, self.config, self.clock(), launch)
        settings = config.get('settings') or pipeline.get('settings') or {}
        last = history[-1] if history else {}
        result = dict(run_id=run_id, state=state, reason=reason, stalled=stalled, stage=pipeline.get('stage'),
                      epoch=len(history), max_epochs=settings.get('epochs') or pipeline.get('max_epochs'),
                      settings=settings, model=config.get('model'), data_version=config.get('data_version'),
                      tokenizer=config.get('tokenizer'),
                      git_commit=config.get('git_commit') or pipeline.get('git_commit'),
                      gpu=(config.get('environment') or {}).get('gpu'),
                      created_utc=config.get('created_utc') or pipeline.get('created_utc'),
                      updated_utc=pipeline.get('updated_utc'), finished_utc=pipeline.get('finished_utc'),
                      train_loss=last.get('train_loss'), val_loss=last.get('val_loss'),
                      best_val_loss=min((r['val_loss'] for r in history), default=None),
                      epoch_seconds_avg=pipeline.get('epoch_seconds_avg'), eta_seconds=pipeline.get('eta_seconds'),
                      samples=sorted(f for f in files if f.startswith('samples/') and f.endswith('.png')),
                      has_checkpoint='last.pt' in files, has_best='best.pt' in files, launch=launch)
        if with_history:
            result.update(history=history, error=pipeline.get('error'), sessions=config.get('sessions', []),
                          checkpoint_sync=pipeline.get('checkpoint_sync'))
        return result

    def list(self):
        return [self.summary(run_id) for run_id in self.run_ids()]

    def active(self):
        return [run for run in self.list() if run['state'] in ACTIVE]


def now_utc(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
