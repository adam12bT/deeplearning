"""Source, exact codec round trip and frozen-model generation under same controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw

from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig,CompositionalTransformer


def main():
    torch.set_num_threads(4)
    out=Path('runs/snow_volcano_review/source_codec_generation');out.mkdir(exist_ok=False)
    checkpoint_path=Path('checkpoints/model_condition_consistency/best.pt')
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    fields=checkpoint['conditions_metadata']['condition_fields'];names=checkpoint['conditions_metadata']['condition_names']
    root=Path('dataset_consistency_candidate')
    manifest=json.loads((root/'manifest.json').read_text())
    codec_path=Path(checkpoint['tokenizer']['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==checkpoint['tokenizer']['checkpoint_sha256']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**checkpoint['config'])).to(device).eval()
    model.load_state_dict(checkpoint['model_state']);codec=load_tokenizer(codec_path,device)
    scenes=[('night','plains','snow','none','none'),('night','plains','rock','none','none'),
            ('night','volcano','rock','none','none'),('day','plains','snow','none','none')]
    sheet=Image.new('RGB',(1184,4*240+40),'#202028');draw=ImageDraw.Draw(sheet)
    draw.text((5,7),'SOURCE | CODEC RECONSTRUCTION | GENERATED - two examples per group; same controls, different layouts expected',fill='white')
    report=dict(checkpoint=str(checkpoint_path),epoch=checkpoint['epoch'],
                checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                tokenizer_sha256=checkpoint['tokenizer']['checkpoint_sha256'],
                manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),examples=[],
                limitations='Eight validation references only. Generations are new samples with the same controls, not reconstructions of the reference. Foreground RGB is descriptive, not a snow classifier. No snow+volcano source exists.')
    for row,values in enumerate(scenes):
        labels=dict(zip(fields,values));pool=sorted([e for e in manifest if e['split']=='val' and all(e[f]==v for f,v in labels.items())],key=lambda e:e['filename'])
        assert len(pool)>=2
        for sample,e in enumerate((pool[0],pool[len(pool)//2])):
            seed=735401+sample
            with Image.open(root/e['path']) as im:source=np.asarray(im.convert('RGB')).copy()
            image=torch.from_numpy(source).permute(2,0,1).unsqueeze(0).float().to(device)/127.5-1
            with torch.inference_mode():
                reconstructed=((codec.decode_from_indices(codec.encode_to_indices(image))+1)/2).clamp(0,1)
            reconstruction=(reconstructed[0].permute(1,2,0).cpu().numpy()*255).round().astype('uint8')
            conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,values)]],device=device)
            torch.manual_seed(seed)
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                tokens=model.generate(conditions,temperature=1.,top_k=50)
            h,w=checkpoint['tokenizer']['grid']
            with torch.inference_mode():
                generated=((codec.decode_from_indices(tokens.reshape(-1,h,w))+1)/2).clamp(0,1)
            generation=(generated[0].permute(1,2,0).cpu().numpy()*255).round().astype('uint8')
            tag='_'.join(values)+f'_{sample+1}'
            pictures={'source':source,'reconstruction':reconstruction,'generation':generation}
            mse=float(np.mean(((source.astype('float32')-reconstruction)/255)**2))
            report['examples'].append(dict(features=labels,source_filename=e['filename'],split='val',seed=seed,
                reconstruction_mse=mse,foreground_mean_rgb={k:v[52:64].mean((0,1)).tolist() for k,v in pictures.items()}))
            for col,(kind,pixels) in enumerate(pictures.items()):
                Image.fromarray(pixels).save(out/f'{tag}_{kind}.png')
                x=sample*592+col*196;y=40+row*240
                draw.text((x+3,y+2),f'{values[0]}/{values[1]}/{values[2]}',fill='white')
                draw.text((x+3,y+18),f'#{sample+1} {kind}',fill='white')
                sheet.paste(Image.fromarray(pixels).resize((192,192),Image.Resampling.NEAREST),(x,y+38))
            print(f'{values}: example {sample+1}, reconstruction MSE {mse:.6f}',flush=True)
    sheet.save(out/'comparison.png')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Source vs tokenizer vs generation</h1><p>Two examples per row. Source and reconstruction are the same validation image; generation is a fresh image with the same controls. No snow+volcano source exists.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery ready: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
