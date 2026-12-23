"""Fixed validation crops for every prop and supported ground/lighting stratum."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4)
    out=Path('runs/all_object_codec_audit');out.mkdir(exist_ok=False)
    identity=json.loads(Path('checkpoints/tokens_consistency_candidate/tokenizer.json').read_text())
    root=Path(identity['dataset_root']);manifest=json.loads((root/'manifest.json').read_text())
    assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()==identity['manifest_sha256']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[Path(identity['checkpoint']),Path('checkpoints/pixel_patches_all_objects/tokenizer.pt')]
    codecs=[load_tokenizer(p,device) for p in paths]
    assert torch.equal(codecs[0].codebook,codecs[1].codebook[:len(codecs[0].codebook)])
    empty={e['matched_group']:e for e in manifest if e['split']=='val' and e['objects']=='none'}
    groups={}
    for e in manifest:
        if e['split']=='val' and e['objects']!='none':groups.setdefault((e['objects'],e['sky'],e['ground']),[]).append(e)
    metrics=[];visuals={}
    for (obj,sky,ground),pool in sorted(groups.items()):
        pool=sorted(pool,key=lambda e:e['filename'])
        for i in range(4):
            e=pool[i*len(pool)//4]
            with Image.open(root/e['path']) as im:source=np.asarray(im.convert('RGB')).copy()
            with Image.open(root/empty[e['matched_group']]['path']) as im:background=np.asarray(im.convert('RGB')).copy()
            yy,xx=np.where((source!=background).any(2));assert len(xx)>0
            x0,x1=max(0,int(xx.min())-2),min(64,int(xx.max())+3)
            y0,y1=max(0,int(yy.min())-2),min(64,int(yy.max())+3)
            x=torch.from_numpy(source).permute(2,0,1).float()[None].to(device)/127.5-1
            pictures=[source[y0:y1,x0:x1]];errors=[]
            for codec in codecs:
                with torch.inference_mode():b=((codec.decode_from_indices(codec.encode_to_indices(x))+1)*127.5).clamp(0,255).round().byte()[0].permute(1,2,0).cpu().numpy()[y0:y1,x0:x1]
                a=pictures[0].astype('float32')/255;bb=b.astype('float32')/255
                edge=[]
                for axis in (0,1):
                    ga=np.diff(a,axis=axis);gb=np.diff(bb,axis=axis);active=np.abs(ga).max(2)>.08
                    edge.extend(np.abs(ga-gb).mean(2)[active].tolist())
                errors.append(dict(mse=float(((a-bb)**2).mean()),edge_mae=float(np.mean(edge)) if edge else 0.))
                pictures.append(b)
            metrics.append(dict(filename=e['filename'],objects=obj,sky=sky,ground=ground,old=errors[0],candidate=errors[1]))
            if i==0 and (obj,sky) not in visuals:visuals[obj,sky]=(ground,pictures)
    summary={}
    for obj in sorted({m['objects'] for m in metrics}):
        selected=[m for m in metrics if m['objects']==obj]
        summary[obj]=dict(images=len(selected),old_mse=float(np.mean([m['old']['mse'] for m in selected])),
            candidate_mse=float(np.mean([m['candidate']['mse'] for m in selected])),
            old_edge_mae=float(np.mean([m['old']['edge_mae'] for m in selected])),
            candidate_edge_mae=float(np.mean([m['candidate']['edge_mae'] for m in selected])))
    passed=all(s['candidate_mse']<=s['old_mse']+1e-6 and s['candidate_edge_mae']<.04 for s in summary.values())
    report=dict(passed=passed,summary=summary,examples=metrics,
        codecs=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        selection='Four evenly spaced sorted validation filenames per object/sky/ground stratum; first visual per object and sky. No fitting.',
        limitation='Development reconstruction gate, not generation quality or unseen-combination evidence.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    html=['<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Every object: source / old codec / all-object codec</h1><p>Fixed validation references. No generation. Backgrounds are encoded too; object labels remain separate controls.</p>']
    for obj in sorted(summary):
        board=Image.new('RGB',(720,4*242+30),'#202028');draw=ImageDraw.Draw(board)
        draw.text((5,6),obj+' | SOURCE / OLD 3072 / ALL-OBJECT CANDIDATE',fill='white')
        for row,sky in enumerate(('dawn','day','sunset','night')):
            ground,pictures=visuals[obj,sky]
            for col,pixels in enumerate(pictures):
                im=Image.fromarray(pixels);im.save(out/f'{obj}_{sky}_{col}.png')
                scale=max(1,min(10,224//im.width,208//im.height))
                x,y=col*240+4,row*242+30;draw.text((x,y),f'{sky}/{ground}',fill='white')
                board.paste(im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST),(x,y+24))
        board.save(out/f'{obj}.png');html.append(f'<h2>{obj}</h2><img style="max-width:100%;image-rendering:pixelated" src="{obj}.png">')
    (out/'index.html').write_text('\n'.join(html)+'</body></html>')
    print(json.dumps(summary,indent=2));print(f'Gate passed: {passed}',flush=True)
    if not passed:raise SystemExit('Object codec gate failed; no extraction/training')


if __name__=='__main__':main()
