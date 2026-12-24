"""Start one Kaggle training run (used by the GitHub workflow). Never handles secret values.

Refuses while the kernel is queued or running: pushing a new version would
cancel the active run. Kaggle credentials come from ~/.kaggle (set by the workflow).

    python -m mlops.kaggle.launch --run-id <id> --commit <sha> --per-combination 32 --epochs 30 ...
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mlops.kaggle.prepare_kernel import build
from mlops.run_request import RunRequest, load_config

ACTIVE = ('queued', 'running')


def kaggle(*arguments):
    result = subprocess.run([sys.executable, '-m', 'kaggle', *arguments], capture_output=True, text=True)
    return result.returncode, (result.stdout + result.stderr).strip()


def kernel_state(kernel_id, runner=kaggle):
    """'none' if the kernel was never pushed; else Kaggle's status word, lowercased."""
    code, text = runner('kernels', 'status', kernel_id)
    if code:
        if '404' in text or 'not found' in text.lower(): return 'none'
        raise RuntimeError(f'Could not read Kaggle status: {text[-300:]}')
    # e.g. 'owner/slug has status "KernelWorkerStatus.RUNNING"'
    return text.rsplit('.', 1)[-1].strip('"\' ').lower() if 'status' in text else 'unknown'


def launch(request, config, out, runner=kaggle):
    k = config['kaggle']
    kernel_id = f"{k['username']}/{k['kernel_slug']}"
    state = kernel_state(kernel_id, runner)
    if state in ACTIVE:
        raise SystemExit(f'A Kaggle run is already {state}; only one training run at a time.')
    build(request, k['username'], out, config, slug=k['kernel_slug'], secrets_dataset=k['secrets_dataset'])
    code, text = runner('kernels', 'push', '-p', str(out), '--accelerator', k['accelerator'],
                        '-t', str(k['timeout_seconds']))
    print(text, flush=True)
    if code or 'successfully pushed' not in text.lower():
        raise SystemExit(f'Kaggle push failed: {text[-300:]}')
    return kernel_id


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--per-combination', type=int, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--model-size', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--resume', choices=['true', 'false'], default='false')
    parser.add_argument('--out', default='build/kaggle')
    args = parser.parse_args()
    config = load_config()
    request = RunRequest(run_id=args.run_id, git_commit=args.commit, per_combination=args.per_combination,
                         epochs=args.epochs, batch_size=args.batch_size, model_size=args.model_size,
                         seed=args.seed, resume=args.resume == 'true').validate(config)
    kernel = launch(request, config, Path(args.out))
    print(json.dumps(dict(run_id=request.run_id, kernel=kernel, commit=request.git_commit)), flush=True)


if __name__ == '__main__':
    main()
