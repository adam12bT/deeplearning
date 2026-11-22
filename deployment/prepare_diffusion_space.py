"""Export a strict inference-only, independently versioned diffusion release."""
import hashlib
import json
from pathlib import Path
import shutil
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'checkpoints/diffusion_independent_controls/best.pt'
    target = ROOT / 'deployment/diffusion_space'
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    bundle = {key: checkpoint[key] for key in ('config', 'model_state', 'conditions_metadata', 'epoch')}
    bundle['source_checkpoint_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    torch.save(bundle, target / 'model.pt')
    (target / 'transformer').mkdir(exist_ok=True)
    (target / 'transformer/__init__.py').write_text('', encoding='utf-8')
    for name in ('landscape_diffusion.py', 'diffusion_inserter.py'):
        shutil.copy2(ROOT / 'transformer' / name, target / 'transformer' / name)
    record = dict(version='diffusion-controls-v1', epoch=bundle['epoch'],
                  source_checkpoint_sha256=bundle['source_checkpoint_sha256'],
                  artifact_sha256=hashlib.sha256((target / 'model.pt').read_bytes()).hexdigest(),
                  sampling_steps=100, guidance=2., source=str(source.relative_to(ROOT)))
    (target / 'release.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
