"""Validation-only reconstruction gate for the selected large model's codec."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from tokenizer.checkpoints import load_tokenizer


def main():
    p=argparse.ArgumentParser();p.add_argument('--tokenizer');p.add_argument('--out',default='runs/expanded_large_preparation')
    args=p.parse_args()
    torch.set_num_threads(4)
    root=Path('dataset_snow_candidate');out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load('checkpoints/model_pixel_patches_larger/best.pt',map_location='cpu',weights_only=True)
    identity=checkpoint['tokenizer'];codec_path=Path(args.tokenizer or identity['checkpoint'])
    if not args.tokenizer:assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    codec=load_tokenizer(codec_path,device)
    entries=[e for e in json.loads((root/'manifest.json').read_text()) if e['split']=='val']
    groups={'original':lambda e:e['ground']!='snow' and e['objects']!='campsite',
            'campsite':lambda e:e['objects']=='campsite','snow':lambda e:e['ground']=='snow',
            'ice':lambda e:e['water']=='frozen_lake','igloos':lambda e:e['objects'] in ('igloo','igloo_trees'),
            'snowy_pines':lambda e:e['ground']=='snow' and e['objects'] in ('trees','igloo_trees')}
    report=dict(tokenizer_sha256=hashlib.sha256(codec_path.read_bytes()).hexdigest(),tokenizer=str(codec_path),
        dataset_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        selection='64 evenly spaced filenames per validation stratum; groups overlap; no test images.',
        thresholds=dict(pixel_mse=.0008,edge_gradient_mae=.04),groups={})
    for name,predicate in groups.items():
        pool=sorted(filter(predicate,entries),key=lambda e:e['filename'])
        rows=[pool[i*len(pool)//min(64,len(pool))] for i in range(min(64,len(pool)))]
        metrics=[];pictures=[]
        for start in range(0,len(rows),8):
            chunk=rows[start:start+8];arrays=[]
            for e in chunk:
                with Image.open(root/e['path']) as image:arrays.append(np.asarray(image).copy())
            a=torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).float().to(device)/255
            with torch.inference_mode():b=((codec.decode_from_indices(codec.encode_to_indices(a*2-1))+1)/2).clamp(0,1)
            for i in range(len(chunk)):
                edges=[]
                for axis in (1,2):
                    ga=torch.diff(a[i],dim=axis);gb=torch.diff(b[i],dim=axis)
                    mask=ga.abs().amax(0)>.08
                    edges.extend((ga-gb).abs().mean(0)[mask].tolist())
                metrics.append((float((a[i]-b[i]).square().mean()),float(np.mean(edges)) if edges else 0.))
                if len(pictures)<4:pictures.append((arrays[i],(b[i].permute(1,2,0).cpu().numpy()*255).round().astype('uint8')))
        mean=np.mean(metrics,axis=0)
        report['groups'][name]=dict(images=len(rows),pixel_mse=float(mean[0]),edge_gradient_mae=float(mean[1]),
            max_pixel_mse=max(m[0] for m in metrics),filenames=[e['filename'] for e in rows])
        sheet=Image.new('RGB',(4*196,2*218),'#202028');draw=ImageDraw.Draw(sheet)
        for i,pair in enumerate(pictures):
            for j,pixels in enumerate(pair):
                draw.text((i*196+3,j*218+3),name+(' source' if j==0 else ' reconstruction'),fill='white')
                sheet.paste(Image.fromarray(pixels).resize((192,192),Image.Resampling.NEAREST),(i*196,j*218+22))
        sheet.save(out/f'{name}_reconstruction.png')
        print(name,report['groups'][name]['pixel_mse'],report['groups'][name]['edge_gradient_mae'],flush=True)
    report['passed']=all(g['pixel_mse']<.0008 and g['edge_gradient_mae']<.04 for g in report['groups'].values())
    report['limitation']='Loose fidelity gate, not a perceptual quality guarantee; inspect the source/reconstruction sheets.'
    (out/'tokenizer_check.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit('Codec gate failed; do not extract tokens')
    print('Validation reconstruction gate passed',flush=True)


if __name__=='__main__':main()
