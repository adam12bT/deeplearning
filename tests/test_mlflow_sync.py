"""Phase 2: MLflow rebuilt from run records, repeatable and resume-safe."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from mlops.mlflow_sync import LocalRunSource, run_params, sync_all
from mlops.tracking import is_remote

RUN = 'run-20261224-120000-abc123'


def write_run(root, state='running', epochs=1, commit='a' * 40, extra_session=False, error=None):
    run = Path(root) / RUN; (run / 'samples').mkdir(parents=True, exist_ok=True)
    sessions = [dict(git_commit='a' * 40, gpu='Tesla T4')] + ([dict(git_commit=commit, gpu='Tesla T4')] if extra_session else [])
    config = dict(run_id=RUN, git_commit='a' * 40, settings=dict(run_id=RUN, git_commit=commit, per_combination=8,
                  epochs=max(epochs, 2), batch_size=16, model_size='large', seed=1, lr=3e-4, patience=6, resume=extra_session),
                  model=dict(n_layer=6, n_head=6, n_embd=384),
                  data=dict(generator='g', generator_seed=1, per_combination=8, fixed_test_per_combination=4),
                  data_version=dict(manifest_sha256='m' * 64, test_fingerprint='t' * 64, images=10),
                  tokenizer=dict(sha256='k' * 64, revision='r' * 40), tokenizer_release='landscape-large-v1',
                  environment=dict(gpu='Tesla T4'), sessions=sessions)
    (run / 'run_config.json').write_text(json.dumps(config))
    (run / 'pipeline.json').write_text(json.dumps(dict(run_id=RUN, state=state, stage=state,
                                                       updated_utc=f'2026-12-24T12:0{epochs}:00', error=error)))
    history = [dict(epoch=i, train_loss=2. / i, val_loss=2.5 / i, seconds=30., lr=1e-4) for i in range(1, epochs + 1)]
    (run / 'history.json').write_text(json.dumps(history))
    for i in range(1, epochs + 1):
        Image.new('RGB', (8, 8), (i, 2, 3)).save(run / 'samples' / f'epoch_{i:03d}.png')
    return run


class ParamsTests(unittest.TestCase):
    def test_remote_uris_are_detected(self):
        self.assertTrue(is_remote('https://example.com/mlflow'))
        self.assertTrue(is_remote('databricks'))
        self.assertFalse(is_remote('sqlite:///x.db'))

    def test_resume_changes_no_parameter(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = run_params(json.loads((write_run(tmp) / 'run_config.json').read_text()))
            resumed = run_params(json.loads((write_run(tmp, epochs=3, commit='b' * 40, extra_session=True)
                                             / 'run_config.json').read_text()))
            self.assertEqual(first, resumed)


@unittest.skipUnless(importlib.util.find_spec('mlflow'), 'Install MLflow to test the sync')
class SyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.runs = self.root / 'runs'
        self.uri = 'sqlite:///' + (self.root / 'tracking.db').as_posix()
        self.cache = self.root / 'cache'
        from unittest.mock import patch
        patcher = patch.dict('os.environ', {'MLFLOW_LOCAL_DIR': str(self.root / 'mlflow')})
        patcher.start(); self.addCleanup(patcher.stop)
        self.addCleanup(self.close_database)

    def close_database(self):
        from mlflow.tracking._tracking_service.utils import _get_store
        _get_store(self.uri).engine.dispose()

    def sync(self): return sync_all(LocalRunSource(self.runs), self.uri, self.cache)

    def mlflow_run(self):
        from mlflow import MlflowClient
        client = MlflowClient(self.uri)
        experiment = client.get_experiment_by_name('Kaggle training runs')
        [run] = client.search_runs([experiment.experiment_id])
        return client, run

    def test_live_run_then_finish_then_rebuild_is_idempotent(self):
        write_run(self.runs)
        self.assertEqual(self.sync(), {RUN: 'running'})
        client, run = self.mlflow_run()
        self.assertEqual(run.info.status, 'RUNNING')
        self.assertEqual(run.data.params['dataset_manifest_sha256'], 'm' * 64)
        write_run(self.runs, state='finished', epochs=3, commit='b' * 40, extra_session=True)
        self.assertEqual(self.sync(), {RUN: 'finished'})
        self.assertEqual(self.sync(), {RUN: 'skipped'})
        client, run = self.mlflow_run()
        self.assertEqual(run.info.status, 'FINISHED')
        self.assertEqual([m.step for m in client.get_metric_history(run.info.run_id, 'val_loss')], [1, 2, 3])
        self.assertEqual(run.data.tags['session_commits'], 'aaaaaaaaaaaa,bbbbbbbbbbbb')
        samples = [a.path for a in client.list_artifacts(run.info.run_id, 'samples')]
        self.assertEqual(samples, ['samples/epoch_001.png', 'samples/epoch_002.png', 'samples/epoch_003.png'])

    def test_failed_run_shows_reason(self):
        write_run(self.runs, state='failed', error=dict(stage='extracting_tokens', message='exit 1', log_tail='boom'))
        self.assertEqual(self.sync(), {RUN: 'failed'})
        _, run = self.mlflow_run()
        self.assertEqual(run.info.status, 'FAILED')
        self.assertEqual((run.data.tags['error_stage'], run.data.tags['error_log_tail']), ('extracting_tokens', 'boom'))


if __name__ == '__main__':
    unittest.main()
