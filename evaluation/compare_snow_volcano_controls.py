"""Frozen-model, same-seed ground and landform control comparison."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig, CompositionalTransformer


def main():
    torch.set_num_threads(4)
    out=Path('runs/snow_volcano_review/control_comparison')
    out.mkdir(exist_ok=False)
    path=Path('checkpoints/model_condition_consistency/best.pt')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    fields=checkpoint['conditions_metadata']['condition_fields']
    names=checkpoint['conditions_metadata']['condition_names']
    codec_path=Path(checkpoint['tokenizer']['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==checkpoint['tokenizer']['checkpoint_sha256']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**checkpoint['config'])).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    codec=load_tokenizer(codec_path,device)
    scenes=[('night','volcano','snow','none','none'),
            ('night','volcano','rock','none','none'),
            ('night','volcano','sand','none','none'),
            ('night','mountains','snow','none','none')]
    seeds=[735301,735302,735303,735304]
    sheet=Image.new('RGB',(1040,4*294),'#202028');draw=ImageDraw.Draw(sheet)
    report=dict(checkpoint=str(path),epoch=checkpoint['epoch'],
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seeds=seeds,
        temperature=1.,top_k=50,requests=[],
        note='Each image generated separately with the same per-column seed reset for each request. Same seed matches RNG draws, not geometry. Visual control diagnostic, not a final benchmark.')
    manifest=json.loads(Path('dataset_consistency_candidate/manifest.json').read_text())
    html=['<html><head><style>body{background:#202028;color:white;font:16px sans-serif}img{max-width:100%;image-rendering:pixelated}</style></head><body><h1>Does volcano override snow?</h1><p>Rows: volcano+snow, volcano+rock, volcano+sand, mountains+snow. Same seed in each column. Water and objects: none. Actual 64x64 outputs; no retraining.</p><img src="comparison.png">']
    for row,values in enumerate(scenes):
        labels=dict(zip(fields,values));folder=out/'_'.join(values);folder.mkdir()
        counts=dict(Counter(e['split'] for e in manifest if all(e[f]==v for f,v in labels.items())))
        report['requests'].append(dict(features=labels,split_counts=counts))
        conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,values)]],device=device)
        for col,seed in enumerate(seeds):
            torch.manual_seed(seed)
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                tokens=model.generate(conditions,temperature=1.,top_k=50)
            with torch.inference_mode():
                h,w=checkpoint['tokenizer']['grid']
                pixels=((codec.decode_from_indices(tokens.reshape(-1,h,w))+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()[0]
            image=Image.fromarray(pixels);image.save(folder/f'seed_{seed}.png')
            torch.save(tokens.cpu(),folder/f'seed_{seed}_tokens.pt')
            x,y=col*260,row*294
            draw.text((x+4,y+4),f'{values[1]} / {values[2]} | {seed}',fill='white')
            sheet.paste(image.resize((256,256),Image.Resampling.NEAREST),(x,y+28))
            print(f'Completed {values[1]} + {values[2]}, seed {seed}',flush=True)
    sheet.save(out/'comparison.png')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('\n'.join(html)+'</body></html>')
    print(f'Finished: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
