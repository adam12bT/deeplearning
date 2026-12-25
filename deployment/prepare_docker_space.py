"""Assemble the Docker Space (API + React app + admin + MLflow) and optionally upload it.

    python deployment/prepare_docker_space.py                      # build/docker_space only
    python deployment/prepare_docker_space.py --upload --space OWNER/NAME --replace

Only source code and small configs go to the Space: no weights, data or secrets.
The model is downloaded at start-up from the release in models/registry.json,
or from the deployment pointer the admin page writes.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'deployment/docker_space'
SOURCES = [
    ('backend', '**/*.py'), ('mlops', '*.py'), ('transformer', '*.py'), ('tokenizer', '*.py'),
    ('frontend/src', '**/*'), ('frontend/public', '**/*'),
]
FILES = ['datasets/__init__.py', 'datasets/generate_compositional.py', 'models/registry.json', 'configs/training.json', 'frontend/package.json', 'frontend/package-lock.json',
         'frontend/index.html', 'frontend/vite.config.ts', 'frontend/tsconfig.json']
BINARY = {'.png', '.jpg', '.jpeg', '.gif', '.ico', '.webp', '.woff', '.woff2'}
SKIP = ('__pycache__', 'backend/tests/')
FORBIDDEN = ('.env', '.pt', '.pth', '.ckpt', '.safetensors', '.npz', 'token')


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def build(target):
    target = Path(target)
    if target.exists(): shutil.rmtree(target)
    shutil.copytree(TEMPLATE, target)
    copied = []
    for folder, pattern in SOURCES:
        for path in sorted((ROOT / folder).glob(pattern)):
            relative = path.relative_to(ROOT).as_posix()
            if not path.is_file() or any(s in relative for s in SKIP): continue
            copied.append(relative)
    copied += FILES
    for relative in copied:
        name = relative.rsplit('/', 1)[-1].lower()
        if name.endswith(FORBIDDEN) or name.startswith('.env'):
            raise SystemExit(f'Refusing to ship {relative}')
        destination = target / relative; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    # Windows checkouts may hold CRLF; the Linux build needs LF (Dockerfile RUN lines).
    for path in target.rglob('*'):
        if path.is_file() and path.suffix.lower() not in BINARY:
            data = path.read_bytes()
            if b'\r\n' in data: path.write_bytes(data.replace(b'\r\n', b'\n'))
    dirty = bool(git('status', '--porcelain', '--', *{c.split('/')[0] for c in copied}))
    source = dict(repository='https://github.com/adam12bT/deeplearning', commit=git('rev-parse', 'HEAD'),
                  uncommitted_changes=dirty, files=len(copied))
    (target / 'SPACE_SOURCE.json').write_text(json.dumps(source, indent=2) + '\n')
    return source


def upload(target, space, token=None):
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    info = api.space_info(space)
    if info.sdk != 'docker':
        print(f'{space} uses sdk={info.sdk}; the README in this upload switches it to docker.')
    # Replace the Space's files with this app (.gitattributes is always kept;
    # the old files stay in the Space's git history). The Space itself is untouched.
    commit = api.upload_folder(folder_path=str(target), repo_id=space, repo_type='space', delete_patterns=['*'],
                               commit_message='Deploy pixel landscape app (API, web app, admin, MLflow)')
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(ROOT / 'build/docker_space'))
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--space', help='Target Space, e.g. adamnouassida5/assistance')
    parser.add_argument('--replace', action='store_true', help='Confirm that the Space files are replaced')
    args = parser.parse_args()
    source = build(args.out)
    print(f'Built {args.out}: {source["files"]} files from {source["commit"][:12]}'
          + (' (with uncommitted changes)' if source['uncommitted_changes'] else ''))
    if args.upload:
        if not args.space or not args.replace:
            raise SystemExit('--upload needs --space OWNER/NAME and --replace (the Space files are replaced)')
        if args.space in ('adamnouassida5/deeplearning', 'adamnouassida5/dot_camp'):
            raise SystemExit(f'{args.space} hosts another live app; refusing.')
        print('Uploaded:', upload(args.out, args.space).commit_url)


if __name__ == '__main__':
    main()
