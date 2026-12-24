"""Manual deploy and roll back. Only the model version the Space loads changes.

Deploy: finished run -> immutable release in the release repo (tagged) ->
load + verify + one smoke image -> record in deployments/active.json -> swap.
If any step fails, the current model keeps serving. One action at a time.
"""
import json
from pathlib import Path
import tempfile
import threading
import traceback

from backend.admin.runs import now_utc
from backend.inference import Pointer

ACTIVE_PATH = 'deployments/active.json'
HISTORY_LIMIT = 20


class Busy(RuntimeError):
    pass


class DeploymentStore:
    """deployments/active.json in the release repo: the current pointer and earlier ones."""
    def __init__(self, repo_id, token, api=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.repo_id = repo_id; self.token = token; self.api = api

    def read(self):
        from huggingface_hub import hf_hub_download
        try:
            path = hf_hub_download(self.repo_id, ACTIVE_PATH, repo_type='model', token=self.token, force_download=True)
        except Exception as error:
            if 'not found' in str(error).lower() or '404' in str(error) or 'EntryNotFound' in type(error).__name__:
                return None
            raise
        return json.loads(Path(path).read_text())

    def write(self, record, message):
        from huggingface_hub import CommitOperationAdd
        data = (json.dumps(record, indent=2) + '\n').encode()
        self.api.create_commit(repo_id=self.repo_id, repo_type='model', commit_message=message,
                               operations=[CommitOperationAdd(ACTIVE_PATH, data)])


class ReleasePublisher:
    """Turns a finished run into an immutable, tagged release (once per run)."""
    def __init__(self, release_repo, run_repo, registry_path, config, token, api=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.release_repo = release_repo; self.run_repo = run_repo; self.registry_path = Path(registry_path)
        self.config = config; self.token = token; self.api = api

    def existing(self, version):
        tags = {t.name: t.target_commit for t in self.api.list_repo_refs(self.release_repo, repo_type='model').tags}
        return tags.get(version)

    def run_tokenizer(self, run_id, directory):
        """The tokenizer the run trained with: its own extended one, or the pinned base.

        build_bundle then checks it against the checkpoint, so a model never ships
        with the wrong tokenizer.
        """
        from huggingface_hub import hf_hub_download
        config = json.loads(Path(hf_hub_download(self.run_repo, f'runs/{run_id}/run_config.json', repo_type='model',
                                                 token=self.token, local_dir=directory)).read_text())
        if (config.get('tokenizer') or {}).get('extended'):
            return hf_hub_download(self.run_repo, f'runs/{run_id}/tokenizer.pt', repo_type='model',
                                   token=self.token, local_dir=directory)
        registry = json.loads(self.registry_path.read_text())
        release = config.get('tokenizer_release') or self.config['tokenizer_release']
        remote = registry['releases'][release]['remote']
        return hf_hub_download(remote['repo_id'], f"{remote['path']}/tokenizer.pt",
                               revision=remote['revision'], repo_type='model', token=self.token)

    def publish(self, run_id, step=lambda text: None):
        from huggingface_hub import hf_hub_download
        from mlops.release import build_bundle, verify_release
        version = run_id
        revision = self.existing(version)
        with tempfile.TemporaryDirectory() as tmp:
            if revision:
                step('Release already published; verifying it')
                local = hf_hub_download(self.release_repo, f'{version}/release.json', repo_type='model',
                                        revision=revision, token=self.token)
                record = json.loads(Path(local).read_text())
                return Pointer(version, self.release_repo, revision, version, record['checkpoint_sha256'])
            step('Downloading the best checkpoint')
            checkpoint = hf_hub_download(self.run_repo, f'runs/{run_id}/best.pt', repo_type='model',
                                         token=self.token, local_dir=tmp)
            step('Downloading the tokenizer')
            tokenizer = self.run_tokenizer(run_id, tmp)
            step('Building the release')
            target = Path(tmp) / 'release' / version
            record = build_bundle(version, checkpoint, tokenizer, target)
            verify_release(target)
            step('Publishing the release')
            commit = self.api.upload_folder(repo_id=self.release_repo, repo_type='model', folder_path=str(target),
                                            path_in_repo=version, commit_message=f'Publish immutable release {version}')
            self.api.create_tag(self.release_repo, tag=version, revision=commit.oid, repo_type='model')
            return Pointer(version, self.release_repo, commit.oid, version, record['checkpoint_sha256'])


class DeployManager:
    def __init__(self, holder, deployments, publisher, runs, default_pointer):
        self.holder = holder; self.deployments = deployments; self.publisher = publisher
        self.runs = runs; self.default_pointer = default_pointer
        self.job = dict(state='idle'); self._lock = threading.Lock()

    # ---------- reading ----------
    def record(self):
        record = self.deployments.read()
        if record: return record
        pointer = self.default_pointer()
        return dict(active=dict(pointer.to_dict(), run_id=None, deployed_utc=None, source='registry'), history=[])

    def active_pointer(self):
        active = self.record()['active']
        return Pointer(**{k: active[k] for k in Pointer.__dataclass_fields__})

    # ---------- actions ----------
    def start(self, action, run_id=None, background=True):
        with self._lock:
            if self.job.get('state') == 'running':
                raise Busy(f"A {self.job['action']} is already in progress.")
            self.job = dict(state='running', action=action, run_id=run_id, step='Starting', started_utc=now_utc())
        worker = threading.Thread(target=self._run, args=(action, run_id), daemon=True)
        if background: worker.start()
        else: worker.run()
        return self.job

    def _step(self, text):
        self.job = dict(self.job, step=text)

    def _run(self, action, run_id):
        try:
            result = self._deploy(run_id) if action == 'deploy' else self._rollback()
            self.job = dict(self.job, state='succeeded', step='Done', finished_utc=now_utc(), **result)
        except Exception as error:
            message = str(error) or type(error).__name__
            self.job = dict(self.job, state='failed', error=message[:500], finished_utc=now_utc(),
                            detail=traceback.format_exc()[-1500:])

    def _switch(self, pointer, run_id, smoke, history, message):
        self._step('Switching the live model')
        active = dict(pointer.to_dict(), run_id=run_id, deployed_utc=now_utc(), smoke=smoke)
        self.deployments.write(dict(active=active, history=history[:HISTORY_LIMIT]), message)
        return active

    def _deploy(self, run_id):
        self._step('Checking the run')
        run = self.runs.summary(run_id)
        if run['state'] != 'finished': raise ValueError('Only finished runs can be deployed.')
        if not run['has_best']: raise ValueError('This run has no best checkpoint.')
        record = self.record()
        if record['active'].get('version') == run_id: raise ValueError('This run is already live.')
        pointer = self.publisher.publish(run_id, self._step)
        self._step('Loading and generating one test image')
        model, smoke = self.holder.prepare(pointer)
        active = self._switch(pointer, run_id, smoke, [record['active']] + record['history'],
                              f'Deploy {run_id}')
        self.holder.swap(model)
        return dict(version=pointer.version, smoke=smoke, active=active)

    def _rollback(self):
        self._step('Finding the previous model')
        record = self.record()
        if not record['history']: raise ValueError('There is no earlier model to roll back to.')
        previous = record['history'][0]
        pointer = Pointer(**{k: previous[k] for k in Pointer.__dataclass_fields__})
        self._step('Loading and generating one test image')
        model, smoke = self.holder.prepare(pointer)
        active = self._switch(pointer, previous.get('run_id'), smoke,
                              [record['active']] + record['history'][1:], f'Roll back to {pointer.version}')
        self.holder.swap(model)
        return dict(version=pointer.version, smoke=smoke, active=active)
