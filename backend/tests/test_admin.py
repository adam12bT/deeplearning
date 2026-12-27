"""Phase 4: admin login, run history, start/resume, deploy/roll back, local serving.

Everything external (GitHub, Hugging Face, the model) is faked.
"""
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.admin.auth import Auth, MAX_FAILURES
from backend.admin.deploy import Busy, DeployManager
from backend.admin.github import GitHubError
from backend.admin.runs import RunReader, derive
from backend.admin.training import TrainingLauncher
from backend.app import create_app
from backend.inference import ModelHolder, Pointer
from backend.runtime import Runtime
from backend.settings import Settings
from mlops.run_request import load_config

CONFIG = load_config()
RUN_A = 'run-20261224-100000-aaaaaa'
RUN_B = 'run-20261224-110000-bbbbbb'
HEADERS = {'X-Admin': '1'}
SCENE = dict(sky='night', landform='mountains', ground='rock', water='lake', objects='none')


def iso(seconds_ago=0):
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat(timespec='seconds')


class Entry:
    def __init__(self, path, blob_id): self.path = path; self.blob_id = blob_id


class FakeHub:
    """In-memory run repo: list_repo_tree + hf_hub_download + create_commit."""
    def __init__(self): self.files = {}; self.version = 0

    def put(self, path, data):
        self.version += 1
        self.files[path] = (data if isinstance(data, bytes) else json.dumps(data).encode(), self.version)

    def list_repo_tree(self, repo_id, path_in_repo, recursive, repo_type):
        return [Entry(p, f'oid{v}') for p, (_, v) in self.files.items() if p.startswith(path_in_repo + '/')]

    def download(self, repo_id, path, **kwargs):
        target = Path(tempfile.mkdtemp()) / 'f'; target.write_bytes(self.files[path][0]); return str(target)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        for op in operations:
            data = op.path_or_fileobj
            self.put(op.path_in_repo, Path(data).read_bytes() if isinstance(data, str) else data)


def add_run(hub, run_id, state, updated_seconds_ago=0, epochs=2, checkpoint=True, error=None):
    settings = dict(run_id=run_id, git_commit='c' * 40, per_combination=8, epochs=4, batch_size=16,
                    model_size='large', seed=1, lr=3e-4, patience=6, resume=False)
    hub.put(f'runs/{run_id}/pipeline.json', dict(run_id=run_id, state=state, stage=state, error=error,
                                                 updated_utc=iso(updated_seconds_ago), eta_seconds=60))
    hub.put(f'runs/{run_id}/run_config.json', dict(run_id=run_id, settings=settings, git_commit='c' * 40,
                                                   model=dict(n_layer=6), data_version=dict(manifest_sha256='m' * 64)))
    hub.put(f'runs/{run_id}/history.json', [dict(epoch=i, train_loss=1. / i, val_loss=1.5 / i, seconds=30.)
                                            for i in range(1, epochs + 1)])
    hub.put(f'runs/{run_id}/samples/epoch_001.png', b'\x89PNG')
    if checkpoint:
        hub.put(f'runs/{run_id}/last.pt', b'w'); hub.put(f'runs/{run_id}/best.pt', b'w')


class FakeGitHub:
    def __init__(self, fail=False): self.dispatched = []; self.fail = fail
    def head_sha(self): return 'd' * 40
    def dispatch(self, inputs):
        if self.fail: raise GitHubError('GitHub refused to start the training workflow.')
        self.dispatched.append(inputs)


class DeriveTests(unittest.TestCase):
    def state(self, pipeline, launch=None): return derive(pipeline, CONFIG, datetime.now(timezone.utc).timestamp(), launch)

    def test_states_and_reasons(self):
        self.assertEqual(self.state(dict(state='queued', updated_utc=iso()))[0], 'queued')
        self.assertEqual(self.state(dict(state='queued', updated_utc=iso(3600)))[0], 'queued')   # Kaggle GPU queue
        late = self.state(dict(state='queued', updated_utc=iso(CONFIG['queued_timeout_seconds'] + 60)))[1]
        self.assertIn('did not start', late); self.assertIn('quota', late)
        self.assertIn('GitHub launch', self.state(dict(state='queued', updated_utc=iso()), dict(conclusion='failure'))[1])
        self.assertEqual(self.state(dict(state='running', updated_utc=iso(60)))[0], 'running')
        state, reason, stalled = self.state(dict(state='running', updated_utc=iso(3600)))
        self.assertEqual((state, stalled), ('failed', True)); self.assertIn('resume', reason)
        self.assertEqual(self.state(dict(state='failed', error=dict(stage='training', message='OOM')))[1], 'training: OOM')
        self.assertEqual(self.state(dict(state='finished'))[0], 'finished')


class Base(unittest.TestCase):
    def setUp(self):
        self.hub = FakeHub()
        patcher = patch('huggingface_hub.hf_hub_download', self.hub.download)
        patcher.start(); self.addCleanup(patcher.stop)
        self.reader = RunReader('owner/runs', None, CONFIG, api=self.hub, tree_ttl=0)
        from mlops.checkpoint_store import CheckpointStore
        self.store = CheckpointStore('owner/runs', api=self.hub)
        self.github = FakeGitHub()
        self.training = TrainingLauncher(self.reader, self.store, self.github, CONFIG)

    def client(self, runtime):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        registry = Path(tmp.name) / 'registry.json'
        registry.write_text(json.dumps(dict(active_version='t', releases={'t': dict(
            status='approved', checkpoint_sha256='a' * 64, epoch=1, parameters=1)})))
        settings = Settings('', 'm', None, 'owner/space', ('http://localhost:5173',), registry)
        client = TestClient(create_app(settings, runtime), base_url='https://testserver')
        self.addCleanup(client.close)
        return client

    def runtime(self, **parts):
        return Runtime(auth=Auth('correct horse', 's' * 64), config=CONFIG, runs=self.reader,
                       training=self.training, **parts)

    def logged_in(self, runtime=None):
        client = self.client(runtime or self.runtime())
        self.assertEqual(client.post('/admin/login', json={'password': 'correct horse'}, headers=HEADERS).status_code, 200)
        return client


class AuthTests(Base):
    def test_login_cookie_is_httponly_secure_strict(self):
        client = self.client(self.runtime())
        response = client.post('/admin/login', json={'password': 'correct horse'}, headers=HEADERS)
        cookie = response.headers['set-cookie'].lower()
        for part in ('httponly', 'secure', 'samesite=strict'): self.assertIn(part, cookie)
        self.assertEqual(client.get('/admin/runs', headers=HEADERS).status_code, 200)

    def test_admin_routes_need_login_and_header(self):
        client = self.client(self.runtime())
        self.assertEqual(client.get('/admin/runs', headers=HEADERS).status_code, 401)
        client.post('/admin/login', json={'password': 'correct horse'}, headers=HEADERS)
        self.assertEqual(client.get('/admin/runs').status_code, 403)          # cookie alone is not enough
        client.post('/admin/logout', headers=HEADERS)
        self.assertEqual(client.get('/admin/runs', headers=HEADERS).status_code, 401)

    def test_wrong_passwords_lock_login(self):
        client = self.client(self.runtime())
        for _ in range(MAX_FAILURES):
            self.assertEqual(client.post('/admin/login', json={'password': 'x'}, headers=HEADERS).status_code, 401)
        response = client.post('/admin/login', json={'password': 'correct horse'}, headers=HEADERS)
        self.assertEqual(response.status_code, 429)

    def test_unconfigured_admin_is_explained(self):
        runtime = self.runtime(); runtime.auth = Auth('')
        response = self.client(runtime).post('/admin/login', json={'password': 'x'}, headers=HEADERS)
        self.assertEqual(response.json()['error']['code'], 'admin_not_configured')


class RunTests(Base):
    def test_history_list_detail_and_samples(self):
        add_run(self.hub, RUN_A, 'finished')
        client = self.logged_in()
        runs = client.get('/admin/runs', headers=HEADERS).json()['runs']
        self.assertEqual([(r['run_id'], r['state'], r['epoch'], r['best_val_loss']) for r in runs], [(RUN_A, 'finished', 2, .75)])
        detail = client.get(f'/admin/runs/{RUN_A}', headers=HEADERS).json()
        self.assertEqual(len(detail['history']), 2)
        image = client.get(f'/admin/runs/{RUN_A}/samples/epoch_001.png', headers=HEADERS)
        self.assertEqual((image.status_code, image.headers['content-type']), (200, 'image/png'))
        self.assertEqual(client.get(f'/admin/runs/{RUN_A}/samples/..%2Fbest.pt', headers=HEADERS).status_code, 404)
        self.assertEqual(client.get('/admin/runs/../etc', headers=HEADERS).status_code, 404)

    def test_start_records_queued_run_then_dispatches(self):
        client = self.logged_in()
        response = client.post('/admin/runs', headers=HEADERS, json=dict(per_combination=32, epochs=30,
                                                                       batch_size=16, model_size='large'))
        self.assertEqual(response.status_code, 200, response.text)
        run = response.json(); self.assertEqual(run['state'], 'queued')
        [inputs] = self.github.dispatched
        self.assertEqual((inputs['run_id'], inputs['epochs'], inputs['resume']), (run['run_id'], 30, 'false'))

    def test_only_one_run_at_a_time(self):
        add_run(self.hub, RUN_A, 'running')
        response = self.logged_in().post('/admin/runs', headers=HEADERS,
                                         json=dict(per_combination=32, epochs=30, batch_size=16, model_size='large'))
        self.assertEqual(response.status_code, 409); self.assertFalse(self.github.dispatched)

    def test_invalid_settings_and_launch_failure_are_reported(self):
        client = self.logged_in()
        bad = client.post('/admin/runs', headers=HEADERS, json=dict(per_combination=12, epochs=30, batch_size=16, model_size='large'))
        self.assertEqual(bad.status_code, 422)
        self.github.fail = True
        failed = client.post('/admin/runs', headers=HEADERS, json=dict(per_combination=32, epochs=3, batch_size=16, model_size='small'))
        self.assertEqual(failed.status_code, 502)
        [run] = client.get('/admin/runs', headers=HEADERS).json()['runs']
        self.assertEqual(run['state'], 'failed'); self.assertIn('GitHub refused', run['reason'])

    def test_resume_stalled_run_keeps_settings(self):
        add_run(self.hub, RUN_A, 'running', updated_seconds_ago=7200)
        client = self.logged_in()
        response = client.post(f'/admin/runs/{RUN_A}/resume', headers=HEADERS, json={'epochs': 6})
        self.assertEqual(response.status_code, 200, response.text)
        [inputs] = self.github.dispatched
        self.assertEqual((inputs['run_id'], inputs['resume'], inputs['epochs'], inputs['per_combination']),
                         (RUN_A, 'true', 6, 8))

    def test_finished_run_cannot_be_resumed(self):
        add_run(self.hub, RUN_A, 'finished')
        response = self.logged_in().post(f'/admin/runs/{RUN_A}/resume', headers=HEADERS, json={})
        self.assertEqual(response.status_code, 409)


class FakeModel:
    def __init__(self, pointer): self.pointer = pointer; self.parameters = 1; self.epoch = 1


class FakeHolder:
    def __init__(self, fail=False):
        self.current = None; self.loading = False; self.error = None; self.fail = fail; self.swaps = []
    def prepare(self, pointer):
        if self.fail: raise ValueError('smoke image failed')
        return FakeModel(pointer), dict(seed=0, seconds=1.5)
    def swap(self, model): self.current = model; self.swaps.append(model.pointer.version)
    def generate(self, scene, seed, temperature):
        if self.current is None: return None
        buffer = io.BytesIO(); Image.new('RGB', (64, 64)).save(buffer, format='PNG')
        return self.current, buffer.getvalue(), 2.0


class MemoryDeployments:
    def __init__(self): self.record = None; self.messages = []
    def read(self): return self.record
    def write(self, record, message): self.record = json.loads(json.dumps(record)); self.messages.append(message)


class FakePublisher:
    def publish(self, run_id, step):
        return Pointer(run_id, 'owner/releases', 'e' * 40, run_id, 'f' * 64)


DEFAULT = Pointer('landscape-large-v1', 'owner/releases', 'b' * 40, 'landscape-large-v1', 'a' * 64)


class DeployTests(Base):
    def manager(self, holder=None):
        self.holder = holder or FakeHolder(); self.deployments = MemoryDeployments()
        return DeployManager(self.holder, self.deployments, FakePublisher(), self.reader, lambda: DEFAULT)

    def test_deploy_then_roll_back(self):
        add_run(self.hub, RUN_A, 'finished'); add_run(self.hub, RUN_B, 'finished')
        manager = self.manager()
        manager.start('deploy', RUN_A, background=False)
        self.assertEqual(manager.job['state'], 'succeeded', manager.job)
        manager.start('deploy', RUN_B, background=False)
        record = self.deployments.record
        self.assertEqual(record['active']['version'], RUN_B)
        self.assertEqual([h['version'] for h in record['history']], [RUN_A, 'landscape-large-v1'])
        manager.start('rollback', background=False)
        self.assertEqual(self.deployments.record['active']['version'], RUN_A)
        self.assertEqual(self.holder.swaps, [RUN_A, RUN_B, RUN_A])

    def test_failed_smoke_test_keeps_current_model(self):
        add_run(self.hub, RUN_A, 'finished')
        manager = self.manager(FakeHolder(fail=True))
        manager.start('deploy', RUN_A, background=False)
        self.assertEqual(manager.job['state'], 'failed'); self.assertIn('smoke image failed', manager.job['error'])
        self.assertIsNone(self.deployments.record); self.assertEqual(self.holder.swaps, [])

    def test_only_finished_runs_and_one_action_at_a_time(self):
        add_run(self.hub, RUN_A, 'running')
        manager = self.manager()
        manager.start('deploy', RUN_A, background=False)
        self.assertIn('Only finished runs', manager.job['error'])
        manager.job = dict(state='running', action='deploy')
        with self.assertRaises(Busy): manager.start('rollback')
        client = self.logged_in(self.runtime(deploy=manager, holder=self.holder))
        self.assertEqual(client.post('/admin/rollback', headers=HEADERS).status_code, 409)

    def test_roll_back_without_history_is_explained(self):
        manager = self.manager(); manager.start('rollback', background=False)
        self.assertIn('no earlier model', manager.job['error'])


class LocalServingTests(Base):
    def test_public_generation_uses_live_model_and_reports_loading(self):
        holder = FakeHolder()
        client = self.client(self.runtime(holder=holder))
        loading = client.post('/v1/generations', json={'scene': SCENE})
        self.assertEqual((loading.status_code, loading.json()['error']['code']), (503, 'model_loading'))
        holder.swap(FakeModel(DEFAULT))
        result = client.post('/v1/generations', json={'scene': SCENE}).json()
        self.assertEqual((result['model_version'], result['checkpoint_sha256']), ('landscape-large-v1', 'a' * 64))
        self.assertEqual(client.get('/health').json()['model_version'], 'landscape-large-v1')

    def test_real_release_loads_verifies_and_generates(self):
        """Tiny random model packaged with the real release builder; checks wiring, not quality."""
        import torch
        from mlops.release import build_bundle
        from transformer.compositional import CompositionalConfig, CompositionalTransformer
        names = dict(sky=['dawn', 'day', 'night', 'sunset'], landform=['plains', 'mountains', 'volcano'],
                     ground=['grass', 'sand', 'rock'], water=['none', 'river', 'lake', 'ocean'],
                     objects=['none', 'trees', 'settlement'])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); codec = tmp / 'tokenizer.pt'
            torch.save(dict(model_type='pixel_patch_v1', codebook=torch.rand(16, 12),
                            config=dict(num_embeddings=16, patch_size=2, in_channels=3)), codec)
            cfg = CompositionalConfig(16, 1024, (4, 3, 3, 4, 3), 1, 1, 16)
            model = CompositionalTransformer(cfg)
            checkpoint = tmp / 'best.pt'
            torch.save(dict(model_type='compositional_v2', epoch=2, config=asdict(cfg), model_state=model.state_dict(),
                            conditions_metadata=dict(condition_fields=list(names), condition_names=names),
                            tokenizer=dict(checkpoint=str(codec), grid=[32, 32], manifest_sha256='m' * 64,
                                           checkpoint_sha256=hashlib.sha256(codec.read_bytes()).hexdigest()),
                            best_val_loss=1.), checkpoint)
            record = build_bundle(RUN_A, checkpoint, codec, tmp / 'release' / RUN_A)
            pointer = Pointer(RUN_A, 'owner/releases', 'e' * 40, RUN_A, record['checkpoint_sha256'])
            holder = ModelHolder(tmp / 'cache', downloader=lambda p, c, t: tmp / 'release' / RUN_A)
            loaded, smoke = holder.prepare(pointer)
            self.assertEqual(smoke['seed'], 0)
            holder.swap(loaded)
            _, png, _ = holder.generate(SCENE, 5, 1.)
            with Image.open(io.BytesIO(png)) as image: self.assertEqual(image.size, (64, 64))
            wrong = Pointer(RUN_A, 'owner/releases', 'e' * 40, RUN_A, '0' * 64)
            with self.assertRaisesRegex(ValueError, 'does not match'): holder.prepare(wrong)


if __name__ == '__main__':
    unittest.main()
