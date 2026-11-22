"""Small fixed-prompt screening of every available full-image best checkpoint.

Not a statistically reliable ranking. All outputs, failures and unsupported
controls are retained; local checkpoints and deployment remain untouched.
"""
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig, CompositionalTransformer
from transformer.landscape_diffusion import LandscapeDiffusion


def digest(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode()); h.update(tensor.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.set_num_threads(4)
    out = Path('runs/model_inventory_audit/screening'); out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    specs = [
        ('day', 'mountains', 'grass', 'river', 'trees'),
        ('night', 'volcano', 'rock', 'lake', 'settlement'),
        ('night', 'mountains', 'snow', 'frozen_lake', 'igloo'),
        ('night', 'plains', 'snow', 'none', 'campsite'),
        ('day', 'volcano', 'snow', 'none', 'none'),
    ]
    paths = sorted(Path('checkpoints').glob('*/best.pt'))
    paths += [Path('checkpoints/landscape_diffusion_v1/last.pt'),
              Path('checkpoints/diffusion_independent_controls/last.pt')]
    records = []; seen = {}
    for path in paths:
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        kind = saved.get('model_type')
        if kind not in ('compositional_v2', 'landscape_diffusion_v1'): continue
        row = dict(checkpoint=path.as_posix(), epoch=saved.get('epoch'), type=kind,
                   checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), scenes=[])
        identity = digest(saved['model_state'])
        if identity in seen:
            row['duplicate_weights_of'] = seen[identity]; records.append(row)
            print('Duplicate', path, 'of', seen[identity], flush=True); continue
        seen[identity] = path.as_posix()
        meta = saved['conditions_metadata']; fields = meta['condition_fields']; names = meta['condition_names']
        board = Image.new('RGB', (640, 5*184), '#202128'); draw = ImageDraw.Draw(board)
        try:
            if kind == 'landscape_diffusion_v1':
                model = LandscapeDiffusion(**saved['config']).to(device).eval(); codec = None
            else:
                model = CompositionalTransformer(CompositionalConfig(**saved['config'])).to(device).eval()
                tok = saved['tokenizer']; codec_path = Path(tok['checkpoint'])
                assert hashlib.sha256(codec_path.read_bytes()).hexdigest() == tok['checkpoint_sha256']
                codec = load_tokenizer(codec_path, device)
            model.load_state_dict(saved['model_state'], strict=True)
            for i, spec in enumerate(specs):
                title = ' / '.join(spec); y = i*184
                draw.text((6, y+4), title, fill='white')
                scene = dict(controls=dict(zip(fields, spec)), seed=882101+i, batch_size=2)
                if any(v not in names[f] for f, v in zip(fields, spec)):
                    scene['status'] = 'unsupported'; draw.text((10, y+60), 'Unsupported labels', fill='orange')
                    row['scenes'].append(scene); continue
                conditions = torch.tensor([[names[f].index(v) for f, v in zip(fields, spec)]]*2, device=device)
                torch.manual_seed(scene['seed']); began = time.perf_counter()
                with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type=='cuda'):
                    if kind == 'landscape_diffusion_v1':
                        pixels = model.sample(conditions, seed=scene['seed'], sampling_steps=100, guidance=2.)
                    else:
                        tokens = model.generate(conditions, temperature=1., top_k=50)
                if codec is not None:
                    with torch.inference_mode(): pixels = codec.decode_from_indices(tokens.reshape(2, *tok['grid']))
                arrays = ((pixels.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8')
                scene.update(status='generated', seconds=round(time.perf_counter()-began,3))
                for j, a in enumerate(arrays):
                    image = Image.fromarray(a)
                    image.save(out/f'{path.parent.name}_{path.stem}_scene{i+1}_{j+1}.png')
                    board.paste(image.resize((160,160), Image.Resampling.NEAREST), (j*168, y+24))
                row['scenes'].append(scene)
            name = f'{path.parent.name}_{path.stem}_sheet.png'; board.save(out/name); row['sheet'] = name
            del model, codec; gc.collect(); torch.cuda.empty_cache()
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        records.append(row)
        (out/'report.json').write_text(json.dumps(dict(specs=specs, records=records,
            protocol='All best full-image models plus both diffusion last checkpoints; identical prompt batch sizes and seed schedule. AR temperature1 topk50; diffusion100steps CFG2. Same integer seeds are not equivalent random samples across architectures. Two samples per request are a screening only. No insertion, layouts, procedural rendering, or filtering.'), indent=2))
        print('Finished', path, row.get('error','OK'), flush=True)
    cards = ''.join(f'<h2>{r["checkpoint"]} (epoch {r["epoch"]})</h2>' +
                    (f'<img src="{r["sheet"]}">' if 'sheet' in r else str(r.get('error',r.get('duplicate_weights_of')))) for r in records)
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Available full-image models: fixed screening</h1><p>Two samples per request; unsupported labels shown. No output filtering. Not a definitive ranking.</p>'+cards+'</body></html>', encoding='utf-8')
    print('DONE',len(records),'generator checkpoints', flush=True)


if __name__ == '__main__': main()
