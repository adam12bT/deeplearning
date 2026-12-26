"""Full training run inside a Kaggle session, from a fresh clone of the repo.

generate data -> validate (fixed test set) -> download pinned tokenizer ->
check it against the new data, extending it if needed -> extract tokens ->
train -> preview samples. After every epoch the checkpoint,
history and status are uploaded to the private Hugging Face run repo, so a
session that dies can be resumed with the same run id.

Run from the repository root:  python -m mlops.kaggle.pipeline --request request.json
Needs HF_TOKEN in the environment. It never prints secrets.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mlops.checkpoint_store import CheckpointStore
from mlops.run_request import RunRequest, load_config

# Relative paths on purpose: the tokens and checkpoints record them, and a
# resumed session must produce identical identities to continue training.
DATASET = 'dataset'
WORK = Path('work')
BASE_TOKENIZER = WORK / 'tokenizer_base.pt'
TOKENIZER = WORK / 'tokenizer.pt'   # what this run trains with (base or extended)
TOKENS = WORK / 'tokens'
CHECKPOINTS = WORK / 'checkpoints'
RUN = WORK / 'run'
SECRET_NAMES = ('HF_TOKEN', 'MLFLOW_TRACKING_PASSWORD', 'MLFLOW_TRACKING_TOKEN')


def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scrub(text):
    for name in SECRET_NAMES:
        value = os.environ.get(name)
        if value: text = text.replace(value, '***')
    return text


class StageError(RuntimeError):
    def __init__(self, stage, message, log_tail=''):
        super().__init__(message); self.stage = stage; self.log_tail = log_tail


class Pipeline:
    def __init__(self, request, config, store, require_gpu=True, python=sys.executable):
        self.request = request; self.config = config; self.store = store
        self.require_gpu = require_gpu; self.python = python
        self.state = dict(run_id=request.run_id, state='starting', stage='preflight', epoch=0,
                          max_epochs=request.epochs, started_utc=now(), updated_utc=now(),
                          error=None, checkpoint_sync=None)
        self._lock = threading.Lock()
        self.synced_epoch = 0   # last epoch whose weights reached Hugging Face

    # ---------- status ----------
    def status(self, stage, state='running', **extra):
        with self._lock:
            self.state.update(stage=stage, state=state, updated_utc=now(), **extra)
            RUN.mkdir(parents=True, exist_ok=True)
            (RUN / 'pipeline.json').write_text(json.dumps(self.state, indent=2))
        print(f'[pipeline] {state}: {stage}', flush=True)

    def sync(self, message, weights=False):
        files = {'pipeline.json': RUN / 'pipeline.json', 'run_config.json': RUN / 'run_config.json',
                 'history.json': RUN / 'history.json', 'status.json': RUN / 'status.json',
                 'validation.json': RUN / 'validation.json', 'tokenizer_check.json': RUN / 'tokenizer_check.json'}
        if weights:
            files.update({'last.pt': CHECKPOINTS / 'last.pt', 'best.pt': CHECKPOINTS / 'best.pt'})
        self.store.upload(self.request.run_id, files, message)

    # ---------- steps ----------
    def command(self, stage, arguments, log_name):
        """Run a step, mirroring output to the Kaggle log and a file."""
        log_path = RUN / log_name
        with log_path.open('a', encoding='utf-8') as log:
            process = subprocess.Popen([self.python, '-u', *arguments], cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                line = scrub(line); log.write(line); log.flush(); print(line, end='', flush=True)
            code = process.wait()
        if code:
            tail = ''.join(log_path.read_text(encoding='utf-8').splitlines(True)[-30:])
            raise StageError(stage, f'{stage} exited with code {code}', tail)

    def preflight(self):
        import torch
        self.status('preflight')
        if self.require_gpu and not torch.cuda.is_available():
            raise StageError('preflight', 'No GPU in this Kaggle session. Enable a GPU accelerator for the kernel.')
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if commit != self.request.git_commit:
            raise StageError('preflight', f'Checked-out commit {commit[:12]} differs from the requested {self.request.git_commit[:12]}')
        return dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                    torch=torch.__version__, python=platform.python_version())

    def write_config(self, environment, prior):
        data = self.config['data']
        record = dict(run_id=self.request.run_id, settings=self.request.to_dict(),
                      model=self.request.model(self.config), git_commit=self.request.git_commit,
                      data=dict(generator=data['generator'], generator_seed=data['generator_seed'],
                                per_combination=self.request.per_combination,
                                fixed_test_per_combination=data['fixed_test_per_combination']),
                      tokenizer_release=self.config['tokenizer_release'], environment=environment,
                      kaggle=dict(kernel_run_type=os.environ.get('KAGGLE_KERNEL_RUN_TYPE')),
                      created_utc=now(), sessions=[])
        if prior:
            # Resuming: everything that defines the run must be unchanged; only epochs may grow.
            # A later commit may resume (e.g. after a bug fix); each session records its commit.
            fixed = lambda r: {**r['settings'], 'epochs': None, 'resume': None, 'git_commit': None}
            if fixed(prior) != fixed(record) or prior['data'] != record['data'] or prior['model'] != record['model']:
                raise StageError('preflight', 'Resume settings differ from the original run')
            if self.request.epochs < prior['settings']['epochs']:
                raise StageError('preflight', 'Resume cannot lower the epoch count')
            record = dict(prior, settings=self.request.to_dict(), environment=environment)
        record['sessions'] = record.get('sessions', []) + [dict(started_utc=now(), git_commit=self.request.git_commit,
                                                                gpu=environment['gpu'])]
        (RUN / 'run_config.json').write_text(json.dumps(record, indent=2))
        return record

    def build_data(self):
        data = self.config['data']
        self.status('generating_data')
        if Path(DATASET).exists(): shutil.rmtree(DATASET)
        self.command('generating_data', ['-m', 'datasets.generate_compositional', '--output-dir', DATASET,
                     '--per-combination', str(self.request.per_combination), '--seed', str(data['generator_seed']),
                     '--fixed-test-per-combination', str(data['fixed_test_per_combination'])], 'data.log')
        self.status('validating_data')
        from datasets.validate_compositional import validate
        try:
            result = validate(ROOT / DATASET)
        except AssertionError as error:
            raise StageError('validating_data', f'Dataset validation failed: {error}') from None
        shutil.copy2(ROOT / DATASET / 'validation.json', RUN / 'validation.json')
        # The original scenes keep their pin when a new biome adds test images;
        # the whole test set has its own pin once it has been recorded.
        pinned, scope, whole = data.get('test_fingerprint'), data.get('test_fingerprint_labels'), data.get('test_fingerprint_all')
        if scope:
            from datasets.validate_compositional import test_fingerprint_for
            original = test_fingerprint_for(ROOT / DATASET, scope)
        else:
            original = result['test_fingerprint']
        if pinned and original != pinned:
            raise StageError('validating_data', 'The fixed test set of the original scenes differs from the pin in configs/training.json')
        if whole and result['test_fingerprint'] != whole:
            raise StageError('validating_data', 'The fixed test set differs from test_fingerprint_all in configs/training.json')
        return dict(manifest_sha256=result['manifest_sha256'], test_fingerprint=result['test_fingerprint'],
                    original_test_fingerprint=original, test_pinned=bool(pinned), test_fully_pinned=bool(whole or (pinned and not scope)),
                    images=result['images'], splits=result['splits'], combinations=result['combinations'])

    def fetch_tokenizer(self):
        self.status('downloading_tokenizer')
        registry = json.loads((ROOT / 'models/registry.json').read_text())
        release = registry['releases'][self.config['tokenizer_release']]
        remote = release['remote']
        if len(remote['revision']) != 40: raise StageError('downloading_tokenizer', 'Registry revision must be a full SHA')
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(remote['repo_id'], f"{remote['path']}/tokenizer.pt", revision=remote['revision'],
                               repo_type='model', token=os.environ.get('HF_TOKEN'))
        WORK.mkdir(exist_ok=True); shutil.copy2(path, BASE_TOKENIZER)
        digest = sha(BASE_TOKENIZER)
        if digest != release['tokenizer_sha256'] or digest != release['files']['tokenizer.pt']:
            raise StageError('downloading_tokenizer', 'Downloaded tokenizer does not match the registry checksum')
        return dict(release=self.config['tokenizer_release'], repo_id=remote['repo_id'],
                    revision=remote['revision'], sha256=digest)

    def prepare_tokenizer(self, prior):
        """Base tokenizer, checked against this run's data and extended when it falls short.

        A resumed run reuses exactly the tokenizer its checkpoint was trained with.
        """
        base = self.fetch_tokenizer()
        info = dict(base, base_sha256=base['sha256'], extended=False)
        if prior:
            before = prior.get('tokenizer') or {}
            if before.get('extended'):
                path = self.store.download(self.request.run_id, 'tokenizer.pt', WORK / 'download')
                if path is None: raise StageError('checking_tokenizer', 'The extended tokenizer of this run is missing')
                shutil.copy2(path, TOKENIZER)
            else:
                shutil.copy2(BASE_TOKENIZER, TOKENIZER)
            if sha(TOKENIZER) != before.get('sha256'):
                raise StageError('checking_tokenizer', 'Tokenizer differs from the one this run was trained with')
            return before
        auto = self.config.get('tokenizer_auto') or {}
        self.status('checking_tokenizer')
        arguments = ['-m', 'tokenizer.auto_extend', '--manifest', f'{DATASET}/manifest.json', '--root', DATASET,
                     '--tokenizer', BASE_TOKENIZER.as_posix(), '--out', TOKENIZER.as_posix(),
                     '--report', (RUN / 'tokenizer_check.json').as_posix(),
                     '--max-bad-fraction', str(auto.get('max_bad_pixel_fraction', 0.02)),
                     '--tolerance', str(auto.get('pixel_tolerance', 4)),
                     '--per-combination', str(auto.get('sample_per_combination', 16)),
                     '--extend-tokens', str(auto.get('extend_tokens', 1024)),
                     '--max-vocab', str(auto.get('max_vocab', 4096)), '--seed', str(auto.get('seed', 731301)),
                     '--margin', str(auto.get('margin', 1.25))]
        if auto.get('target_bad_pixel_fraction') is not None:
            arguments += ['--target', str(auto['target_bad_pixel_fraction']),
                          '--round-tokens', str(auto.get('round_tokens', 512))]
        reference = self.config['data'].get('test_fingerprint_labels')   # the scenes the base tokenizer was built for
        if reference: arguments += ['--reference-labels', json.dumps(reference)]
        if not auto.get('enabled', True): arguments.append('--no-extend')
        self.command('checking_tokenizer', arguments, 'tokenizer.log')
        report = json.loads((RUN / 'tokenizer_check.json').read_text())
        if report['sha256'] != sha(TOKENIZER): raise StageError('checking_tokenizer', 'Tokenizer report does not match')
        after = report.get('after') or report['before']
        info.update(sha256=report['sha256'], extended=report['extended'], vocab_size=report['vocab_size'],
                    base_vocab=report['base_vocab'], added_tokens=report['added_tokens'],
                    bad_pixels_before=report['before']['worst'], bad_pixels_after=after['worst'],
                    baseline=report.get('baseline'), limit=report.get('limit'),
                    worst_combination=after['combinations'][0]['combination'] if after['combinations'] else None,
                    warning=report.get('warning'))
        if info['extended']:
            # Saved with the run: resume and deploy need this exact file.
            self.store.upload(self.request.run_id, {'tokenizer.pt': TOKENIZER}, f'{self.request.run_id}: extended tokenizer')
        if info['warning']: self.status('checking_tokenizer', tokenizer_warning=info['warning'])
        return info

    def extract(self):
        self.status('extracting_tokens')
        if TOKENS.exists(): shutil.rmtree(TOKENS)
        self.command('extracting_tokens', ['training/extract_tokens.py', '--manifest', f'{DATASET}/manifest.json',
                     '--search-root', DATASET, '--checkpoint', TOKENIZER.as_posix(),
                     '--output-dir', TOKENS.as_posix(), '--batch-size', '64'], 'tokens.log')

    def restore(self):
        """Bring back the checkpoint of an earlier session of this run."""
        CHECKPOINTS.mkdir(parents=True, exist_ok=True)
        scratch = WORK / 'download'
        for name, target in (('last.pt', CHECKPOINTS / 'last.pt'), ('best.pt', CHECKPOINTS / 'best.pt'),
                             ('history.json', RUN / 'history.json')):
            path = self.store.download(self.request.run_id, name, scratch)
            if path is None and name == 'last.pt':
                raise StageError('preflight', 'This run has no saved checkpoint to resume from')
            if path: shutil.copy2(path, target)
        return len(json.loads((RUN / 'history.json').read_text())) if (RUN / 'history.json').exists() else 0

    def train(self):
        model = self.request.model(self.config)
        arguments = ['training/train_compositional.py', '--tokens-dir', TOKENS.as_posix(),
                     '--out-dir', CHECKPOINTS.as_posix(), '--run-dir', RUN.as_posix(),
                     '--epochs', str(self.request.epochs), '--batch-size', str(self.request.batch_size),
                     '--lr', str(self.request.lr), '--patience', str(self.request.patience),
                     '--seed', str(self.request.seed), '--n-layer', str(model['n_layer']),
                     '--n-head', str(model['n_head']), '--n-embd', str(model['n_embd'])]
        if self.request.resume: arguments += ['--resume', (CHECKPOINTS / 'last.pt').as_posix()]
        self.status('training')
        stop = threading.Event()
        watcher = threading.Thread(target=self.watch_epochs, args=(stop,), daemon=True)
        watcher.start()
        try:
            self.command('training', arguments, 'train.log')
        finally:
            stop.set(); watcher.join()
        self.sync_epoch(final=True)

    def watch_epochs(self, stop, interval=10, heartbeat=60):
        last_beat = time.monotonic()
        while not stop.wait(interval):
            if self.sync_epoch():
                last_beat = time.monotonic()
            elif time.monotonic() - last_beat >= heartbeat:
                self.heartbeat(); last_beat = time.monotonic()

    def heartbeat(self):
        """Keep 'last update' fresh between epochs; a missed beat is harmless."""
        self.status('training')
        try:
            self.store.upload(self.request.run_id, {'pipeline.json': RUN / 'pipeline.json'},
                              f'{self.request.run_id}: heartbeat')
        except Exception as error:
            print(f'[pipeline] heartbeat upload failed: {type(error).__name__}', flush=True)

    def epoch_samples(self, epoch):
        """Sample sheet from the newest checkpoint. Failure is recorded, never fatal."""
        out = RUN / 'samples' / f'epoch_{epoch:03d}.png'
        if out.exists(): return out
        try:
            self.command('sampling', ['-m', 'mlops.epoch_samples', '--checkpoint',
                                      (CHECKPOINTS / 'last.pt').as_posix(), '--out', out.as_posix()],
                         'samples.log')
            return out
        except StageError as error:
            self.status('training', sample_error=dict(epoch=epoch, message=str(error)))
            return None

    def sync_epoch(self, final=False):
        """After each completed epoch: samples, then weights, history and status.

        Upload failures never stop training; they are retried on the next tick.
        Returns True when an epoch was uploaded.
        """
        history_path = RUN / 'history.json'
        try:
            history = json.loads(history_path.read_text()) if history_path.exists() else []
        except ValueError:
            return False  # half-written; next tick
        done = len(history)
        if not final and done <= self.synced_epoch: return False
        last = history[-1] if history else {}
        seconds = [row['seconds'] for row in history if row.get('seconds')]
        average = sum(seconds) / len(seconds) if seconds else None
        remaining = max(0, self.request.epochs - done)
        self.status('training', epoch=done, last_epoch=last, epoch_seconds_avg=average,
                    eta_seconds=round(average * remaining) if average else None)
        files = {}
        if done and done > self.synced_epoch:
            sheet = self.epoch_samples(done)
            if sheet: files[f'samples/{sheet.name}'] = sheet
        try:
            self.sync(f'{self.request.run_id}: epoch {done}', weights=True)
            if files: self.store.upload(self.request.run_id, files, f'{self.request.run_id}: epoch {done} samples')
            self.synced_epoch = done
            self.status('training', checkpoint_sync=dict(epoch=done, utc=now(), ok=True))
            return True
        except Exception as error:
            self.status('training', checkpoint_sync=dict(epoch=done, utc=now(), ok=False,
                                                         error=scrub(f'{type(error).__name__}: {error}')[:300]))
            if final: raise StageError('training', 'Could not save the final checkpoint to Hugging Face') from None
            return False

    def sample(self):
        """Final sample sheet from the best checkpoint."""
        self.status('sampling')
        out = RUN / 'samples' / 'final_best.png'
        self.command('sampling', ['-m', 'mlops.epoch_samples', '--checkpoint', (CHECKPOINTS / 'best.pt').as_posix(),
                                  '--out', out.as_posix(), '--per-scene', '4'], 'samples.log')
        files = {f'samples/{path.name}': path for path in sorted((RUN / 'samples').glob('*.png'))}
        self.store.upload(self.request.run_id, files, f'{self.request.run_id}: samples')
        return sorted(files)

    # ---------- whole run ----------
    def run(self):
        RUN.mkdir(parents=True, exist_ok=True)
        try:
            environment = self.preflight()
            prior = None
            if self.request.resume:
                prior = self.store.read_json(self.request.run_id, 'run_config.json', WORK / 'download')
                if prior is None: raise StageError('preflight', 'Unknown run id; nothing to resume')
            record = self.write_config(environment, prior)
            self.status('preflight'); self.sync('start' if not prior else 'resume')
            data = self.build_data()
            if prior and prior.get('data_version', {}).get('manifest_sha256') not in (None, data['manifest_sha256']):
                raise StageError('validating_data', 'Regenerated data differs from the original run; cannot resume')
            record['data_version'] = data
            record['tokenizer'] = self.prepare_tokenizer(prior)
            (RUN / 'run_config.json').write_text(json.dumps(record, indent=2))
            self.sync('data ready')
            self.extract()
            if self.request.resume:
                self.state['epoch'] = self.synced_epoch = self.restore()
            self.train()
            trainer = json.loads((RUN / 'status.json').read_text())
            samples = self.sample()
            self.status('finished', state='finished', best_val_loss=trainer.get('best_val_loss'),
                        completed_epoch=trainer.get('completed_epoch'), samples=samples,
                        test_pinned=data['test_pinned'], finished_utc=now())
            self.sync('finished')
            return 0
        except BaseException as error:
            if isinstance(error, StageError):
                failure = dict(stage=error.stage, message=str(error), log_tail=error.log_tail)
            elif isinstance(error, KeyboardInterrupt):
                failure = dict(stage=self.state['stage'], message='Interrupted (session stopped)', log_tail='')
            else:
                failure = dict(stage=self.state['stage'], message=scrub(f'{type(error).__name__}: {error}'),
                               log_tail=scrub(traceback.format_exc()[-3000:]))
            self.status(failure['stage'], state='failed', error=failure, finished_utc=now())
            try:
                self.sync('failed', weights=(CHECKPOINTS / 'last.pt').exists())
            except Exception as sync_error:
                print(f'[pipeline] could not upload failure status: {type(sync_error).__name__}', flush=True)
            print(f"[pipeline] FAILED at {failure['stage']}: {failure['message']}", flush=True)
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--allow-cpu', action='store_true', help='Tests only; Kaggle runs require a GPU')
    args = parser.parse_args()
    os.chdir(ROOT)
    config = load_config()
    request = RunRequest.from_dict(json.loads(args.request.read_text()), config)
    token = os.environ.get('HF_TOKEN')
    if not token: raise SystemExit('HF_TOKEN is not set; attach it as a Kaggle secret')
    store = CheckpointStore(config['checkpoint_repo'], token=token)
    raise SystemExit(Pipeline(request, config, store, require_gpu=not args.allow_cpu).run())


if __name__ == '__main__':
    main()
