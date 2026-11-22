"""Deploy diffusion code with an explicitly pinned, verified inference artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--revision', required=True, help='Full immutable Space commit containing model.pt')
    parser.add_argument('--space', default='adamnouassida5/deeplearning')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in '0123456789abcdef' for c in args.revision):
        raise ValueError('Use a full immutable 40-character commit SHA')
    from huggingface_hub import HfApi, hf_hub_download
    source = ROOT / 'deployment/diffusion_space'
    release = json.loads((source / 'release.json').read_text())
    artifact = Path(hf_hub_download(args.space, 'model.pt', repo_type='space', revision=args.revision))
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != release['artifact_sha256']:
        raise ValueError('Artifact differs from the selected diffusion release')
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in ('app.py', 'README.md', 'requirements.txt', 'release.json'):
            shutil.copy2(source / name, target / name)
        shutil.copy2(artifact, target / 'model.pt')
        (target / 'transformer').mkdir()
        (target / 'transformer/__init__.py').write_text('')
        for name in ('landscape_diffusion.py', 'diffusion_inserter.py'):
            shutil.copy2(ROOT / 'transformer' / name, target / 'transformer' / name)
        if args.dry_run:
            print('Verified release:', release['version'], 'epoch:', release['epoch'])
            return
        commit = HfApi().upload_folder(repo_id=args.space, repo_type='space', folder_path=tmp,
                                      commit_message=f"Deploy verified {release['version']}")
        print(commit.commit_url)


if __name__ == '__main__':
    main()
