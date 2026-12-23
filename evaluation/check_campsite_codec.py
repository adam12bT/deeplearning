"""Validation-only tent/flame crop audit of the exact deployed-to-pilot codec."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer


def flame_mask(a):
    r,g,b=a.astype('float32').transpose(2,0,1)
    return (r>170)&(g>60)&(g<240)&(b<150)&(r>1.1*g)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tokenizer')
    parser.add_argument('--out',default='runs/campsite_codec_audit')
    args=parser.parse_args()
    torch.set_num_threads(4)
    out=Path(args.out);out.mkdir(exist_ok=False)
    identity=json.loads(Path('checkpoints/tokens_consistency_candidate/tokenizer.json').read_text())
    root=Path(identity['dataset_root']);manifest_path=root/'manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()==identity['manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    codec_path=Path(identity['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    if args.tokenizer:
        codec_path=Path(args.tokenizer)
        identity={**identity,'checkpoint':str(codec_path),'checkpoint_sha256':hashlib.sha256(codec_path.read_bytes()).hexdigest()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');codec=load_tokenizer(codec_path,device)
    empty={e['matched_group']:e for e in manifest if e['split']=='val' and e['objects']=='none'}
    rows=[];visuals=[]
    for sky in ('dawn','day','sunset','night'):
        for ground in ('grass','sand','rock'):
            pool=sorted([e for e in manifest if e['split']=='val' and e['objects']=='campsite' and e['sky']==sky and e['ground']==ground],key=lambda e:e['filename'])
            selected=[pool[i*len(pool)//8] for i in range(8)]
            for example,e in enumerate(selected):
                with Image.open(root/e['path']) as im:source=np.asarray(im.convert('RGB')).copy()
                with Image.open(root/empty[e['matched_group']]['path']) as im:background=np.asarray(im.convert('RGB')).copy()
                changed=(source!=background).any(2);yy,xx=np.where(changed)
                assert len(xx)>0
                box=[max(0,int(xx.min())-2),max(0,int(yy.min())-2),min(64,int(xx.max())+3),min(64,int(yy.max())+3)]
                x0,y0,x1,y1=box
                tensor=torch.from_numpy(source).permute(2,0,1).unsqueeze(0).float().to(device)/127.5-1
                with torch.inference_mode():recon=((codec.decode_from_indices(codec.encode_to_indices(tensor))+1)*127.5).clamp(0,255).round().byte()[0].permute(1,2,0).cpu().numpy()
                a=source[y0:y1,x0:x1];b=recon[y0:y1,x0:x1]
                error=(a.astype('float32')-b)/255
                edges=[]
                for axis in (0,1):
                    ga=np.diff(a.astype('float32')/255,axis=axis);gb=np.diff(b.astype('float32')/255,axis=axis)
                    active=np.abs(ga).max(2)>.08
                    edges.extend(np.abs(ga-gb).mean(2)[active].tolist())
                flame_a=flame_mask(a);flame_b=flame_mask(b)
                union=int((flame_a|flame_b).sum())
                metrics=dict(filename=e['filename'],sky=sky,ground=ground,crop_xyxy=box,
                    crop_mse=float((error**2).mean()),crop_mae_8bit=float(np.abs(error).mean()*255),
                    source_edge_gradient_mae=float(np.mean(edges)) if edges else 0.,
                    exact_crop_pixel_fraction=float((a==b).all(2).mean()),
                    source_flame_color_pixels=int(flame_a.sum()),reconstructed_flame_color_pixels=int(flame_b.sum()),
                    flame_color_iou=float((flame_a&flame_b).sum()/union) if union else None)
                rows.append(metrics)
                if example<2:
                    tag=f'{sky}_{ground}_{example+1}'
                    Image.fromarray(source).save(out/f'{tag}_scene_source.png')
                    Image.fromarray(recon).save(out/f'{tag}_scene_reconstruction.png')
                    Image.fromarray(a).save(out/f'{tag}_crop_source.png')
                    Image.fromarray(b).save(out/f'{tag}_crop_reconstruction.png')
                    visuals.append((tag,a,b,metrics))
            print(f'{sky}/{ground}: audited 8 validation campsites',flush=True)
    report=dict(tokenizer=identity,selection='Eight evenly spaced sorted validation filenames per sky/ground stratum; first two displayed per stratum. No model fitting or test images.',
        examples=rows,summary=dict(images=len(rows),crop_mse=float(np.mean([r['crop_mse'] for r in rows])),
        crop_mae_8bit=float(np.mean([r['crop_mae_8bit'] for r in rows])),
        source_edge_gradient_mae=float(np.mean([r['source_edge_gradient_mae'] for r in rows])),
        flame_color_iou=float(np.mean([r['flame_color_iou'] for r in rows if r['flame_color_iou'] is not None]))),
        limitations='Crop is a padded changed-pixel bounding box, including background. Orange color masks are a descriptive diagnostic, not semantic fire detection. No trained output is used in this reconstruction audit; visual review is still required.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    html=['<html><head><style>body{background:#202028;color:white;font:16px sans-serif}section{display:grid;grid-template-columns:repeat(2,minmax(280px,1fr));gap:20px}article{border:1px solid #555;padding:12px}img{image-rendering:pixelated}.scene{width:128px}.crop{width:240px;max-width:45%;vertical-align:top}</style></head><body><h1>Original campsite vs exact tokenizer reconstruction</h1><p>96 validation examples audited; 24 displayed by a fixed selection rule. Left is source; right is reconstruction. Scene zoom 2x, crop zoom preserves pixels. No generation or training in this test.</p><section>']
    for tag,a,b,m in visuals:
        html.append(f'<article><h2>{tag}</h2><p>Source scene / reconstruction</p><img class="scene" src="{tag}_scene_source.png"> <img class="scene" src="{tag}_scene_reconstruction.png"><p>Tent and flame crop: source / reconstruction</p><img class="crop" src="{tag}_crop_source.png"> <img class="crop" src="{tag}_crop_reconstruction.png"><p>Crop mean error: {m["crop_mae_8bit"]:.2f}/255; edge gradient error: {m["source_edge_gradient_mae"]:.4f}</p></article>')
    (out/'index.html').write_text('\n'.join(html)+'</section></body></html>')
    # Compact sheets for visual QA, with native crops enlarged by integer pixels.
    for sky in ('dawn','day','sunset','night'):
        selected=[v for v in visuals if v[0].startswith(sky+'_')]
        board=Image.new('RGB',(672,len(selected)*230+30),'#202028');draw=ImageDraw.Draw(board)
        draw.text((5,6),sky+' campsite crops: SOURCE (left) / TOKENIZER (right)',fill='white')
        for row,(tag,a,b,m) in enumerate(selected):
            y=30+row*230;draw.text((5,y),tag,fill='white')
            for col,pixels in enumerate((a,b)):
                im=Image.fromarray(pixels);scale=min(10,320//im.width,200//im.height)
                board.paste(im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST),(col*336+5,y+22))
        board.save(out/f'{sky}_crops.png')
    print(json.dumps(report['summary'],indent=2));print(f'Gallery: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
