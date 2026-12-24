"""Start or resume a Kaggle run from the admin page: one at a time, recorded first."""
import json
from pathlib import Path
import tempfile
import threading

from backend.admin.github import GitHubError
from backend.admin.runs import now_utc
from mlops.run_request import RunRequest, new_run_id

SETTINGS = ('per_combination', 'epochs', 'batch_size', 'model_size', 'seed')


class LaunchRefused(RuntimeError):
    pass


class TrainingLauncher:
    def __init__(self, reader, store, github, config):
        self.reader = reader; self.store = store; self.github = github; self.config = config
        self._lock = threading.Lock()

    def _write_status(self, run_id, status):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pipeline.json'; path.write_text(json.dumps(status, indent=2))
            self.store.upload(run_id, {'pipeline.json': path}, f"{run_id}: {status['state']} ({status['stage']})")

    def _launch(self, request, extra):
        status = dict(run_id=request.run_id, state='queued', stage='launching', epoch=0,
                      max_epochs=request.epochs, settings=request.to_dict(), git_commit=request.git_commit,
                      created_utc=now_utc(), updated_utc=now_utc(), error=None, **extra)
        self._write_status(request.run_id, status)
        try:
            self.github.dispatch(dict(run_id=request.run_id, per_combination=request.per_combination,
                                      epochs=request.epochs, batch_size=request.batch_size,
                                      model_size=request.model_size, seed=request.seed,
                                      resume=str(request.resume).lower()))
        except GitHubError as error:
            self._write_status(request.run_id, dict(status, state='failed', stage='launching', updated_utc=now_utc(),
                                                    error=dict(stage='launching', message=str(error), log_tail='')))
            raise
        self.reader.tree(refresh=True)
        return self.reader.summary(request.run_id)

    def _refuse_if_busy(self):
        active = self.reader.active()
        if active: raise LaunchRefused(f"Run {active[0]['run_id']} is still {active[0]['state']}; one run at a time.")

    def start(self, settings):
        unknown = set(settings) - set(SETTINGS)
        if unknown: raise ValueError(f'Unknown settings: {sorted(unknown)}')
        with self._lock:
            self._refuse_if_busy()
            request = RunRequest(run_id=new_run_id(), git_commit=self.github.head_sha(), **settings).validate(self.config)
            return self._launch(request, {})

    def resume(self, run_id, epochs=None):
        with self._lock:
            self._refuse_if_busy()
            run = self.reader.summary(run_id)
            if run['state'] != 'failed' or not run['has_checkpoint']:
                raise LaunchRefused('Only failed or stopped runs with a saved checkpoint can be resumed.')
            settings = {k: run['settings'][k] for k in SETTINGS}
            if epochs is not None: settings['epochs'] = epochs
            if settings['epochs'] <= run['epoch']: raise LaunchRefused('Choose more epochs than already completed.')
            request = RunRequest(run_id=run_id, git_commit=self.github.head_sha(), resume=True,
                                 **settings).validate(self.config)
            return self._launch(request, dict(resumed_from_epoch=run['epoch']))
