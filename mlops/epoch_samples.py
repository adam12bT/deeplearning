"""One labelled sample sheet per checkpoint: fixed scenes x a few seeds, in one batch.

    python -m mlops.epoch_samples --checkpoint work/checkpoints/last.pt --out work/run/samples/epoch_001.png
"""
import argparse
import hashlib
from pathlib import Path
import sys

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig, CompositionalTransformer

SCENES = [('day', 'mountains', 'grass', 'river', 'trees'),
          ('sunset', 'volcano', 'rock', 'lake', 'none'),
          ('night', 'plains', 'grass', 'lake', 'settlement')]
# Added to the sheet only when the checkpoint was trained with these values.
EXTRA_SCENES = [('dawn', 'plains', 'marsh', 'lake', 'trees'),
                ('day', 'mountains', 'autumn', 'river', 'trees'),
                ('day', 'plains', 'jungle', 'lake', 'settlement'),
                ('sunset', 'floating', 'grass', 'river', 'trees')]
SCALE = 2; PAD = 4; LABEL = 14


@torch.inference_mode()
def render(checkpoint_path, scenes=None, per_scene=3, seed=1234, device=None):
    """Return a PIL sheet: one row per scene, `per_scene` images each, fixed seed."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('model_type') != 'compositional_v2': raise ValueError('Expected a compositional_v2 checkpoint')
    identity = checkpoint['tokenizer']; codec_path = Path(identity['checkpoint'])
    if hashlib.sha256(codec_path.read_bytes()).hexdigest() != identity['checkpoint_sha256']:
        raise ValueError('Tokenizer does not match the checkpoint')
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CompositionalTransformer(CompositionalConfig(**checkpoint['config'])).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    codec = load_tokenizer(codec_path, device)
    meta = checkpoint['conditions_metadata']; fields = meta['condition_fields']; names = meta['condition_names']
    if scenes is None:
        scenes = SCENES + [s for s in EXTRA_SCENES if all(v in names[f] for f, v in zip(fields, s))]
    rows = [[names[f].index(v) for f, v in zip(fields, scene)] for scene in scenes]
    conditions = torch.tensor([row for row in rows for _ in range(per_scene)], device=device)
    torch.manual_seed(seed)   # same noise every epoch, so sheets are comparable over time
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        tokens = model.generate(conditions)
    h, w = identity['grid']
    pixels = ((codec.decode_from_indices(tokens.reshape(-1, h, w)) + 1) / 2).clamp(0, 1)
    arrays = (pixels.permute(0, 2, 3, 1).float().cpu().numpy() * 255).round().astype('uint8')
    side = 64 * SCALE
    sheet = Image.new('RGB', (PAD + per_scene * (side + PAD), len(scenes) * (side + LABEL + PAD) + PAD), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    for r, scene in enumerate(scenes):
        top = PAD + r * (side + LABEL + PAD)
        draw.text((PAD, top), ' / '.join(scene), fill=(220, 225, 235))
        for c in range(per_scene):
            image = Image.fromarray(arrays[r * per_scene + c]).resize((side, side), Image.Resampling.NEAREST)
            sheet.paste(image, (PAD + c * (side + PAD), top + LABEL))
    return sheet, checkpoint['epoch']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-scene', type=int, default=3)
    args = parser.parse_args()
    sheet, epoch = render(args.checkpoint, per_scene=args.per_scene)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out); print(f'Epoch {epoch} samples: {out}', flush=True)


if __name__ == '__main__':
    main()
