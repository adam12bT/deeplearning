"""Phase 1: fixed test set, run settings, checkpoint store and Kaggle pipeline wiring.

Tiny fixtures only: no dataset generation at full size and no training.
"""
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from PIL import Image

from datasets.generate_compositional import FIELDS, plan_images, reserved
from datasets.validate_compositional import validate
from mlops.checkpoint_store import CheckpointStore
from mlops.kaggle import pipeline as pipeline_module
from mlops.kaggle.pipeline import Pipeline, StageError
from mlops.kaggle.prepare_kernel import build
from mlops.run_request import RunRequest, load_config, new_run_id

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'a' * 40


def request(**changes):
    values = dict(run_id='run-20261224-120000-abc123', git_commit=COMMIT, per_combination=8, epochs=1)
    values.update(changes)
    return RunRequest(**values)


class FixedTestPlanTests(unittest.TestCase):
    choices = [dict(zip(FIELDS, values)) for values in itertools.product(*FIELDS.values())]

    def split(self, rows, split):
        return {(tuple(l.values()), seed) for l, s, seed in rows if s == split}

    def test_growing_data_never_moves_test_images(self):
        small = plan_images(self.choices, 8, 92731, fixed_test=4)
        large = plan_images(self.choices, 32, 92731, fixed_test=4)
        self.assertEqual(self.split(small, 'test'), self.split(large, 'test'))
        self.assertLessEqual(self.split(small, 'train'), self.split(large, 'train'))
        self.assertLessEqual(self.split(small, 'val'), self.split(large, 'val'))
        test_seeds = {seed for _, seed in self.split(large, 'test')}
        other = {seed for _, seed in self.split(large, 'train') | self.split(large, 'val')}
        self.assertFalse(test_seeds & other)

    def test_reserved_combinations_are_test_only(self):
        for labels, split, _ in plan_images(self.choices, 8, 1, fixed_test=2):
            if reserved(labels): self.assertEqual(split, 'test')

    def test_generator_cli_writes_the_planned_fixed_split(self):
        from unittest.mock import patch
        import datasets.generate_compositional as generator
        real = generator.plan_images
        tiny = lambda choices, per, seed, fixed: real(choices[:2], per, seed, fixed)
        with tempfile.TemporaryDirectory() as tmp, patch.object(generator, 'plan_images', tiny), \
                patch('sys.argv', ['gen', '--output-dir', tmp + '/d', '--per-combination', '8',
                                   '--fixed-test-per-combination', '3']):
            generator.main()
            root = Path(tmp) / 'd'
            schema = json.loads((root / 'schema.json').read_text())
            entries = json.loads((root / 'manifest.json').read_text())
            self.assertEqual((schema['fixed_test_per_combination'], schema['split_scheme']), (3, 'fixed_test_v1'))
            self.assertEqual([e['split'] for e in entries].count('test'), 6)
            self.assertEqual(len(entries), 2 * (3 + 8))
            self.assertTrue(all((root / e['path']).is_file() for e in entries))

    def test_legacy_split_is_unchanged(self):
        rows = plan_images(self.choices[:1], 32, 92731)
        self.assertEqual([s for _, s, _ in rows], ['train'] * 24 + ['val'] * 4 + ['test'] * 4)


def write_dataset(root, per_combination, fixed):
    """Tiny schema: 2 skies x 2 landforms, one value elsewhere; (b, q) is held out."""
    names = dict(sky=['a', 'b'], landform=['p', 'q'], ground=['g'], water=['none'], objects=['none'])
    rules = [dict(sky='b', landform='q')]
    schema = dict(schema_version=2, condition_fields=list(names), condition_names=names, heldout_rules=rules,
                  per_combination=per_combination, fixed_test_per_combination=fixed)
    entries = []
    for combo, values in enumerate(itertools.product(*names.values())):
        labels = dict(zip(names, values)); held = labels['sky'] == 'b' and labels['landform'] == 'q'
        splits = ['test'] * fixed + ([] if held else ['val' if i % 8 == 7 else 'train' for i in range(per_combination)])
        for index, split in enumerate(splits):
            # Unique, non-black solid colours; test content is identical whatever per_combination is.
            rgb = (255, 1 + combo, 1 + index) if split == 'test' else (1 + combo, 2 + index % 250, 2 + index // 250)
            key = f'{"_".join(values)}_{split}_{index}'
            filename = f'{key}.png'; path = Path(split) / '_'.join(values) / filename
            (root / path.parent).mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (64, 64), rgb).save(root / path)
            entries.append(dict(filename=filename, path=path.as_posix(), split=split, seed=len(entries) + 1,
                                visible_objects=0, water_pixels=0, **labels))
    (root / 'schema.json').write_text(json.dumps(schema))
    (root / 'manifest.json').write_text(json.dumps(entries))


class FixedTestValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def test_fingerprint_is_stable_when_training_data_grows(self):
        write_dataset(self.base / 'small', 8, 2); write_dataset(self.base / 'large', 16, 2)
        small = validate(self.base / 'small', write_report=False)
        large = validate(self.base / 'large', write_report=False)
        self.assertEqual(small['test_fingerprint'], large['test_fingerprint'])
        self.assertEqual(large['splits']['test'], 4 * 2)

    def test_test_image_moved_into_training_is_rejected(self):
        root = self.base / 'd'; write_dataset(root, 8, 2)
        entries = json.loads((root / 'manifest.json').read_text())
        moved = next(e for e in entries if e['split'] == 'test' and e['sky'] == 'a')
        old = root / moved['path']; moved['split'] = 'train'
        moved['path'] = moved['path'].replace('test/', 'train/', 1)
        (root / moved['path']).parent.mkdir(parents=True, exist_ok=True); old.replace(root / moved['path'])
        (root / 'manifest.json').write_text(json.dumps(entries))
        with self.assertRaises(AssertionError):
            validate(root, write_report=False)


class RunRequestTests(unittest.TestCase):
    def test_valid_request_and_model_preset(self):
        r = request().validate()
        self.assertEqual(r.model(), dict(n_layer=6, n_head=6, n_embd=384))
        self.assertRegex(new_run_id(), r'^run-\d{8}-\d{6}-[0-9a-f]{6}$')

    def test_rejects_bad_values_and_types(self):
        for changes in (dict(per_combination=12), dict(per_combination='8'), dict(epochs=True),
                        dict(batch_size=7), dict(model_size='huge'), dict(git_commit='main'),
                        dict(run_id='../x')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                request(**changes).validate()
        with self.assertRaises(ValueError):
            RunRequest.from_dict(dict(request().to_dict(), token='x'))


class FakeApi:
    def __init__(self, fail=False): self.commits = []; self.fail = fail

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        if self.fail: raise ConnectionError('offline')
        self.commits.append((commit_message, sorted(op.path_in_repo for op in operations)))


class FakeStore(CheckpointStore):
    def __init__(self, fail=False, files=None):
        super().__init__('owner/training', api=FakeApi(fail)); self.files = files or {}

    def download(self, run_id, name, directory):
        if name not in self.files: return None
        path = Path(directory) / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.files[name]); return path


class CheckpointStoreTests(unittest.TestCase):
    def test_only_allowlisted_run_files_are_uploaded(self):
        store = FakeStore()
        for name in ('.env', 'dataset.tar', '../last.pt', 'samples/../x.png'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                store._path('run-x', name)
        self.assertEqual(store._path('run-x', 'samples/day.png'), 'runs/run-x/samples/day.png')


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd(); os.chdir(self.tmp.name); self.addCleanup(os.chdir, self.cwd)
        self.config = load_config()

    def status(self): return json.loads(Path('work/run/pipeline.json').read_text())

    def test_failure_reason_is_recorded_and_uploaded(self):
        store = FakeStore()
        code = Pipeline(request().validate(), self.config, store, require_gpu=False).run()
        self.assertEqual(code, 1)
        state = self.status()
        self.assertEqual((state['state'], state['stage']), ('failed', 'preflight'))
        self.assertIn('differs from the requested', state['error']['message'])
        self.assertEqual(store.api.commits[-1][0], 'failed')
        self.assertIn('runs/run-20261224-120000-abc123/pipeline.json', store.api.commits[-1][1])

    def test_resume_rejects_changed_settings_but_allows_more_epochs(self):
        p = Pipeline(request(resume=True, epochs=5).validate(), self.config, FakeStore(), require_gpu=False)
        Path('work/run').mkdir(parents=True)
        environment = dict(gpu='cpu')
        prior = Pipeline(request(epochs=3).validate(), self.config, FakeStore()).write_config(environment, None)
        resumed = p.write_config(environment, prior)
        self.assertEqual(len(resumed['sessions']), 2)
        changed = Pipeline(request(resume=True, batch_size=32).validate(), self.config, FakeStore())
        with self.assertRaisesRegex(StageError, 'differ'):
            changed.write_config(environment, prior)

    def test_epoch_sync_uploads_weights_and_survives_upload_errors(self):
        Path('work/run').mkdir(parents=True); Path('work/checkpoints').mkdir(parents=True)
        Path('work/checkpoints/last.pt').write_bytes(b'w'); Path('work/run/history.json').write_text(
            json.dumps([dict(epoch=1, train_loss=1., val_loss=1.1, seconds=60., lr=1e-4)]))
        sheet = Path('work/run/samples/epoch_001.png'); sheet.parent.mkdir(parents=True); sheet.write_bytes(b'png')
        good = Pipeline(request(epochs=5).validate(), self.config, FakeStore(), require_gpu=False)
        good.epoch_samples = lambda epoch: sheet
        self.assertTrue(good.sync_epoch())
        commits = dict(good.store.api.commits)
        self.assertIn('runs/run-20261224-120000-abc123/last.pt', commits['run-20261224-120000-abc123: epoch 1'])
        self.assertEqual(commits['run-20261224-120000-abc123: epoch 1 samples'],
                         ['runs/run-20261224-120000-abc123/samples/epoch_001.png'])
        state = self.status()
        self.assertTrue(state['checkpoint_sync']['ok'])
        self.assertEqual((state['epoch_seconds_avg'], state['eta_seconds']), (60., 240))
        self.assertFalse(good.sync_epoch())            # nothing new: no upload
        good.heartbeat()
        self.assertEqual(good.store.api.commits[-1][0], 'run-20261224-120000-abc123: heartbeat')
        bad = Pipeline(request().validate(), self.config, FakeStore(fail=True), require_gpu=False)
        bad.epoch_samples = lambda epoch: None
        bad.sync_epoch()
        self.assertFalse(self.status()['checkpoint_sync']['ok'])
        bad.store.api.fail = False; bad.sync_epoch()   # the next tick retries the same epoch
        self.assertTrue(self.status()['checkpoint_sync']['ok'])
        bad.store.api.fail = True
        with self.assertRaises(StageError):
            bad.sync_epoch(final=True)


class EpochSampleTests(unittest.TestCase):
    def test_sheet_from_tiny_untrained_checkpoint(self):
        """Renders on CPU from a 1-layer random model; checks layout, not quality."""
        import hashlib, torch
        from dataclasses import asdict
        from mlops.epoch_samples import render
        from transformer.compositional import CompositionalConfig, CompositionalTransformer
        names = {f: list(v) for f, v in FIELDS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            codec = Path(tmp) / 'tokenizer.pt'
            torch.save(dict(model_type='pixel_patch_v1', codebook=torch.rand(16, 12),
                            config=dict(num_embeddings=16, patch_size=2, in_channels=3)), codec)
            cfg = CompositionalConfig(16, 1024, tuple(len(v) for v in names.values()), 1, 1, 16)
            torch.manual_seed(0); model = CompositionalTransformer(cfg)
            checkpoint = Path(tmp) / 'last.pt'
            torch.save(dict(model_type='compositional_v2', epoch=3, config=asdict(cfg), model_state=model.state_dict(),
                            conditions_metadata=dict(condition_fields=list(names), condition_names=names),
                            tokenizer=dict(checkpoint=str(codec), grid=[32, 32],
                                           checkpoint_sha256=hashlib.sha256(codec.read_bytes()).hexdigest())), checkpoint)
            sheet, epoch = render(checkpoint, per_scene=1, device=torch.device('cpu'))
            self.assertEqual(epoch, 3)
            # FIELDS includes marsh, autumn, jungle and floating, so four extra rows follow the original three.
            self.assertEqual(sheet.size, (4 + 132, 7 * (128 + 14 + 4) + 4))
            # A checkpoint trained without the added values keeps the three original scenes.
            base = torch.load(checkpoint, weights_only=True)
            base['conditions_metadata']['condition_names']['ground'] = ['grass', 'sand', 'rock']
            base['conditions_metadata']['condition_names']['landform'] = ['plains', 'mountains', 'volcano']
            torch.save(base, checkpoint)
            sheet, _ = render(checkpoint, per_scene=1, device=torch.device('cpu'))
            self.assertEqual(sheet.size, (4 + 132, 3 * (128 + 14 + 4) + 4))


class KernelTests(unittest.TestCase):
    def test_generated_kernel_has_settings_but_no_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = build(request().validate(), 'someone', tmp)
            script = (out / 'train_kernel.py').read_text()
            compile(script, 'train_kernel.py', 'exec')
            self.assertIn('run-20261224-120000-abc123', script)
            self.assertNotIn('__REQUEST__', script)
            self.assertNotRegex(script, r'hf_[A-Za-z0-9]{20,}')
            metadata = json.loads((out / 'kernel-metadata.json').read_text())
            self.assertEqual(metadata['id'], 'someone/pixel-landscape-train')
            self.assertTrue(metadata['is_private'] and metadata['enable_gpu'] and metadata['enable_internet'])
            self.assertEqual(metadata['dataset_sources'], [])
            out = build(request().validate(), 'someone', tmp, secrets_dataset='someone/pixel-train-secrets')
            metadata = json.loads((out / 'kernel-metadata.json').read_text())
            self.assertEqual(metadata['dataset_sources'], ['someone/pixel-train-secrets'])


if __name__ == '__main__':
    unittest.main()


class LaunchTests(unittest.TestCase):
    def setUp(self):
        from mlops.kaggle.launch import launch
        self.launch = launch; self.config = load_config(); self.calls = []
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)

    def runner(self, status, push='Kernel version 7 successfully pushed.'):
        def run(*arguments):
            self.calls.append(arguments)
            if arguments[1] == 'status': return status
            return (0, push)
        return run

    def test_refuses_while_a_run_is_active(self):
        for word in ('RUNNING', 'QUEUED'):
            with self.subTest(word=word), self.assertRaisesRegex(SystemExit, 'only one training run'):
                self.launch(request().validate(), self.config, Path(self.tmp.name),
                            self.runner((0, f'x has status "KernelWorkerStatus.{word}"')))
        self.assertFalse([c for c in self.calls if c[1] == 'push'])

    def test_pushes_on_t4_with_secrets_dataset_when_idle(self):
        self.launch(request().validate(), self.config, Path(self.tmp.name),
                    self.runner((0, 'x has status "KernelWorkerStatus.COMPLETE"')))
        push = [c for c in self.calls if c[1] == 'push'][0]
        self.assertIn('NvidiaTeslaT4', push)
        metadata = json.loads((Path(self.tmp.name) / 'kernel-metadata.json').read_text())
        self.assertEqual(metadata['dataset_sources'], ['adambouacida/pixel-train-secrets'])

    def test_failed_push_is_reported(self):
        with self.assertRaisesRegex(SystemExit, 'push failed'):
            self.launch(request().validate(), self.config, Path(self.tmp.name),
                        self.runner((1, '404 not found'), push='Forbidden'))
