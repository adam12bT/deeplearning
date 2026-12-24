"""Write a pushable Kaggle kernel folder for one run. Never reads or writes secrets.

    python -m mlops.kaggle.prepare_kernel --username <kaggle-user> --smoke --out build/kaggle
    kaggle kernels push -p build/kaggle --accelerator NvidiaTeslaT4
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mlops.run_request import RunRequest, load_config, new_run_id

SLUG = 'pixel-landscape-train'


def build(request, username, out, config=None, slug=SLUG, secrets_dataset=None):
    config = config or load_config()
    request.validate(config)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    source = (Path(__file__).with_name('kernel_template.py')).read_text()
    payload = json.dumps(request.to_dict(), indent=2)
    if "'''" in payload: raise ValueError('Unexpected quote in request')
    script = (source.replace('__REQUEST__', payload)
                    .replace('__REPO_URL__', config['github_repo'])
                    .replace('__CHECKPOINT_REPO__', config['checkpoint_repo']))
    (out / 'train_kernel.py').write_text(script, encoding='utf-8')
    metadata = {'id': f'{username}/{slug}', 'title': slug, 'code_file': 'train_kernel.py',
                'language': 'python', 'kernel_type': 'script', 'is_private': True,
                'enable_gpu': True, 'enable_internet': True,
                'dataset_sources': [secrets_dataset] if secrets_dataset else [],
                'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--username', required=True, help='Your Kaggle username (not a key)')
    parser.add_argument('--out', default='build/kaggle')
    parser.add_argument('--commit', help='Pushed commit to train (default: HEAD)')
    parser.add_argument('--run-id', help='Existing run id, with --resume')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='1 epoch on 8 images per combination')
    parser.add_argument('--per-combination', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--model-size', default='large')
    parser.add_argument('--seed', type=int, default=26431)
    parser.add_argument('--secrets-dataset', help='Private Kaggle dataset <user>/<slug> holding an hf_token file')
    args = parser.parse_args()
    if args.secrets_dataset and args.secrets_dataset.count('/') != 1:
        parser.error('--secrets-dataset must look like <user>/<slug>')
    if args.resume != bool(args.run_id): parser.error('--resume needs --run-id, and --run-id is only for --resume')
    commit = args.commit or subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                           text=True, check=True).stdout.strip()
    request = RunRequest(run_id=args.run_id or new_run_id(), git_commit=commit,
                         per_combination=8 if args.smoke else args.per_combination,
                         epochs=1 if args.smoke else args.epochs, batch_size=args.batch_size,
                         model_size=args.model_size, seed=args.seed, resume=args.resume)
    out = build(request, args.username, args.out, secrets_dataset=args.secrets_dataset)
    print(json.dumps(dict(run_id=request.run_id, git_commit=commit, folder=str(out)), indent=2))


if __name__ == '__main__':
    main()
