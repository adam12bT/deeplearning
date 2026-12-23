"""Frozen-model campsite comparison: familiar ground versus unseen snow."""
import hashlib
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig, CompositionalTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='checkpoints/model_composition_pilot/best.pt')
    parser.add_argument('--out-dir', default='runs/composition_pilot/campfire_comparison_seed731801')
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    path = Path(args.checkpoint)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    fields = ckpt['conditions_metadata']['condition_fields']
    names = ckpt['conditions_metadata']['condition_names']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CompositionalTransformer(CompositionalConfig(**ckpt['config'])).to(device).eval()
    model.load_state_dict(ckpt['model_state'])
    codec_path = Path(ckpt['tokenizer']['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest() == ckpt['tokenizer']['checkpoint_sha256']
    codec = load_tokenizer(codec_path, device)
    manifest = json.loads(Path('dataset_snow_candidate/manifest.json').read_text())
    report = dict(checkpoint=str(path), epoch=ckpt['epoch'], checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), temperature=1., top_k=50, requests=[])
    gallery = ['<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Campsite composition test</h1><p>Actual 64×64 model outputs, enlarged with nearest-neighbor. All samples shown. Campsite requests tent + fire.</p>']
    for sky in ('day', 'night'):
        board = Image.new('RGB', (1040, 1136), '#202028')
        draw = ImageDraw.Draw(board)
        for g, ground in enumerate(('grass', 'snow')):
            values = (sky, 'plains', ground, 'none', 'campsite')
            labels = dict(zip(fields, values))
            counts = dict(Counter(e['split'] for e in manifest if all(e[f] == v for f, v in labels.items())))
            folder = out / '_'.join(values)
            folder.mkdir()
            for batch, seed in enumerate((731801, 731802)):
                conditions = torch.tensor([[names[f].index(v) for f,v in zip(fields, values)]] * 4, device=device)
                torch.manual_seed(seed)
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                    tokens = model.generate(conditions, temperature=1., top_k=50)
                with torch.inference_mode():
                    h,w = ckpt['tokenizer']['grid']
                    pixels = ((codec.decode_from_indices(tokens.reshape(-1,h,w)) + 1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
                row = g * 2 + batch
                draw.text((5,row*284+5), ' / '.join(values) + f' | seed {seed} | ' + ('familiar' if counts.get('train') else 'absent from dataset'), fill='white')
                for k,p in enumerate(pixels):
                    im = Image.fromarray(p)
                    im.save(folder / f'seed_{seed}_{k:03d}.png')
                    board.paste(im.resize((256,256),Image.Resampling.NEAREST),(k*260,row*284+26))
                torch.save(tokens.cpu(),folder/f'seed_{seed}_tokens.pt')
                print(f'Completed {values}, seed {seed}',flush=True)
            report['requests'].append(dict(features=labels, split_counts=counts, seeds=[731801,731802], images=8))
        board.save(out/f'{sky}_comparison.png')
        gallery.append(f'<h2>{sky}</h2><img style="max-width:100%" src="{sky}_comparison.png">')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('\n'.join(gallery)+'</body></html>')
    print(f'Finished: {out / "index.html"}',flush=True)


if __name__ == '__main__':
    main()
