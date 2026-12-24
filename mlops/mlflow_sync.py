"""Rebuild the MLflow dashboard from run records; safe to repeat at any time.

The Hugging Face run repo is the permanent record (written by Kaggle). MLflow
is a view of it: on a Space whose disk resets, the dashboard rebuilds itself.

    python -m mlops.mlflow_sync --local <kaggle-output-or-runs-dir> --once
    python -m mlops.mlflow_sync --hf-repo <owner/repo> --interval 60      # needs HF_TOKEN
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.tracking import RunTracker, local_directory, tracking_uri

EXPERIMENT = 'Kaggle training runs'
TERMINAL = {'finished': 'FINISHED', 'failed': 'FAILED'}
TAG_LIMIT = 4000


class LocalRunSource:
    """runs/<run_id>/{run_config.json,...}; or one flat Kaggle output folder."""
    def __init__(self, root):
        self.root = Path(root)
        flat = self.root / 'pipeline.json'
        self.single = json.loads(flat.read_text(encoding='utf-8'))['run_id'] if flat.exists() else None

    def _dir(self, run_id): return self.root if self.single else self.root / run_id

    def list_runs(self):
        if self.single: return [self.single]
        return sorted(p.name for p in self.root.iterdir() if (p / 'run_config.json').exists())

    def read_json(self, run_id, name):
        path = self._dir(run_id) / name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None

    def samples(self, run_id):
        return sorted(f'samples/{p.name}' for p in (self._dir(run_id) / 'samples').glob('*.png'))

    def fetch(self, run_id, name): return self._dir(run_id) / name


class HFRunSource:
    """Reads runs/<run_id>/... from the private Hugging Face run repo."""
    def __init__(self, repo_id, token, cache_dir, api=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.repo_id = repo_id; self.token = token; self.api = api
        self.cache = Path(cache_dir); self._files = None

    def refresh(self):
        self._files = [f for f in self.api.list_repo_files(self.repo_id, repo_type='model') if f.startswith('runs/')]

    def _names(self, run_id):
        if self._files is None: self.refresh()
        prefix = f'runs/{run_id}/'
        return [f[len(prefix):] for f in self._files if f.startswith(prefix)]

    def list_runs(self):
        if self._files is None: self.refresh()
        return sorted({f.split('/')[1] for f in self._files if f.endswith('/run_config.json')})

    def fetch(self, run_id, name):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(self.repo_id, f'runs/{run_id}/{name}', repo_type='model',
                                    token=self.token, local_dir=str(self.cache / 'hf')))

    def read_json(self, run_id, name):
        if name not in self._names(run_id): return None
        return json.loads(self.fetch(run_id, name).read_text(encoding='utf-8'))

    def samples(self, run_id):
        return sorted(n for n in self._names(run_id) if n.startswith('samples/') and n.endswith('.png'))


def run_params(config):
    """Values that define a run. Epochs are a tag: a resume may raise them."""
    # Commits per session are tags; the first commit is the run's fixed parameter.
    settings = {k: v for k, v in config['settings'].items() if k not in ('epochs', 'resume', 'run_id', 'git_commit')}
    params = {**settings, 'git_commit': config['git_commit'], **{f'model_{k}': v for k, v in config['model'].items()},
              **{f'data_{k}': v for k, v in config['data'].items()}}
    version = config.get('data_version') or {}
    params.update(dataset_manifest_sha256=version.get('manifest_sha256'),
                  test_fingerprint=version.get('test_fingerprint'), data_images=version.get('images'))
    tokenizer = config.get('tokenizer') or {}
    params.update(tokenizer_sha256=tokenizer.get('sha256'), tokenizer_revision=tokenizer.get('revision'),
                  tokenizer_release=config.get('tokenizer_release'), tokenizer_extended=tokenizer.get('extended', False),
                  tokenizer_vocab=tokenizer.get('vocab_size'), tokenizer_added=tokenizer.get('added_tokens'),
                  tokenizer_bad_pixels_before=tokenizer.get('bad_pixels_before'),
                  tokenizer_bad_pixels_after=tokenizer.get('bad_pixels_after'))
    return params


def run_tags(config, status):
    sessions = config.get('sessions', [])
    tags = {'mlflow.runName': config['run_id'], 'source': 'kaggle', 'run_id': config['run_id'],
            'state': status.get('state', 'unknown'), 'stage': status.get('stage', ''),
            'requested_epochs': config['settings']['epochs'], 'last_update_utc': status.get('updated_utc', ''),
            'gpu': (config.get('environment') or {}).get('gpu', ''),
            'session_commits': ','.join(s['git_commit'][:12] for s in sessions), 'sessions': len(sessions)}
    error = status.get('error')
    if error:
        tags.update(error_stage=error.get('stage', ''), error_message=error.get('message', '')[:TAG_LIMIT],
                    error_log_tail=(error.get('log_tail') or '')[-TAG_LIMIT:])
    return tags


def sync_run(source, run_id, uri, cache_dir, experiment=EXPERIMENT):
    """Copy one run into MLflow. Returns 'skipped', 'running' or the terminal state."""
    config = source.read_json(run_id, 'run_config.json')
    status = source.read_json(run_id, 'pipeline.json') or {}
    if not config: return 'skipped'
    directory = Path(cache_dir) / run_id; directory.mkdir(parents=True, exist_ok=True)
    marker_path = directory / 'synced.json'
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    state = status.get('state', 'unknown')
    if marker.get('updated_utc') == status.get('updated_utc') and marker.get('state') in TERMINAL:
        return 'skipped'
    tracker = RunTracker(directory, run_params(config), run_tags(config, status), uri=uri, experiment=experiment)
    history = source.read_json(run_id, 'history.json') or []
    for row in history: tracker.epoch(row)
    if history:
        tracker.metrics({'best_val_loss': min(r['val_loss'] for r in history)}, step=history[-1]['epoch'])
    logged = set(marker.get('samples', []))
    for name in source.samples(run_id):
        if name not in logged:
            tracker.artifact(source.fetch(run_id, name), 'samples'); logged.add(name)
    if state in TERMINAL:
        for name in ('run_config.json', 'pipeline.json', 'validation.json', 'tokenizer_check.json'):
            if source.read_json(run_id, name) is not None: tracker.artifact(source.fetch(run_id, name), 'records')
        tracker.finish(TERMINAL[state])
    marker_path.write_text(json.dumps(dict(updated_utc=status.get('updated_utc'), state=state,
                                           samples=sorted(logged), mlflow_run_id=tracker.run_id), indent=2))
    return state if state in TERMINAL else 'running'


def sync_all(source, uri=None, cache_dir=None, experiment=EXPERIMENT):
    uri = uri or tracking_uri(); cache_dir = Path(cache_dir or local_directory() / 'sync')
    if hasattr(source, 'refresh'): source.refresh()
    results = {}
    for run_id in source.list_runs():
        try:
            results[run_id] = sync_run(source, run_id, uri, cache_dir, experiment)
        except Exception as error:   # one bad run must not hide the others
            results[run_id] = f'error: {type(error).__name__}: {error}'[:300]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--local', type=Path, help='A Kaggle output folder, or a folder of run folders')
    where.add_argument('--hf-repo', help='Private run repo; reads HF_TOKEN from the environment')
    parser.add_argument('--uri', help='MLflow tracking URI (default: MLFLOW_TRACKING_URI or the local store)')
    parser.add_argument('--interval', type=int, default=0, help='Repeat every N seconds (0 = once)')
    args = parser.parse_args()
    if args.local:
        source = LocalRunSource(args.local)
    else:
        import os
        source = HFRunSource(args.hf_repo, os.environ.get('HF_TOKEN'), local_directory() / 'sync')
    while True:
        print(json.dumps(sync_all(source, args.uri), indent=2), flush=True)
        if not args.interval: break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
