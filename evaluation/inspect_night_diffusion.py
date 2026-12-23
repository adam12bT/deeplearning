"""Night-only source/denoised tent, flame and ground diagnostic; no training."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from datasets.build_campsite_candidate import render_campsite
from training.train_diffusion_inserter import RGBCampsitePairs
from transformer.diffusion_inserter import DiffusionInserter


def mean_region(a,b,region):
    return float(np.abs(a.astype('float32')-b).mean(2)[region].mean()) if region.any() else None


def source_edge_strength(a,b,box):
    x0,y0,x1,y1=box;a=a[y0:y1,x0:x1].astype('float32');b=b[y0:y1,x0:x1].astype('float32')
    reference=[];prediction=[]
    for axis in (0,1):
        ga=np.diff(a,axis=axis);gb=np.diff(b,axis=axis);active=np.abs(ga).max(2)>12
        reference.extend(np.abs(ga).mean(2)[active].tolist());prediction.extend(np.abs(gb).mean(2)[active].tolist())
    return dict(source=float(np.mean(reference)) if reference else 0.,generated=float(np.mean(prediction)) if prediction else 0.)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--baseline',default='checkpoints/diffusion_insertion_pilot/best.pt')
    parser.add_argument('--candidate',default='checkpoints/diffusion_ground_refinement/best.pt')
    parser.add_argument('--out',default='runs/night_diffusion_detail_audit')
    args=parser.parse_args()
    torch.set_num_threads(4)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    data=RGBCampsitePairs('val');ids=[]
    for ground in ('grass','sand','rock'):
        pool=sorted([i for i,e in enumerate(data.entries) if e['sky']=='night' and e['ground']==ground],key=lambda i:data.entries[i]['filename'])
        ids += [pool[0],pool[len(pool)//2]]
    examples=[data[i] for i in ids]
    bg,target,mask,edit,obj=[torch.stack([e[j] for e in examples]) for j in range(5)]
    originals=((target+1)*127.5).round().byte().permute(0,2,3,1).numpy()
    backgrounds=((bg+1)*127.5).round().byte().permute(0,2,3,1).numpy()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=dict(baseline=Path(args.baseline),refined=Path(args.candidate))
    outputs={}
    seeds=[737501,737502]
    for name,path in paths.items():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=DiffusionInserter(**checkpoint['config']).to(device).eval();model.load_state_dict(checkpoint['model_state'])
        outputs[name]=[]
        for seed in seeds:
            prediction=model.sample(bg.to(device),mask.to(device),obj.to(device),seed)
            outputs[name].append(((prediction+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy())
        print(f'Generated night detail samples: {name}',flush=True)
    report=dict(selection='Two evenly spaced sorted validation filenames per night/ground stratum; no output-based selection.',
        checkpoints={name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for name,p in paths.items()},
        seeds=seeds,examples=[],limitations='Source tent/fire boxes are renderer-derived and used only for scoring/cropping. Edge strength at source edge locations can also fall with valid placement shifts; it is not a standalone blur metric. RGB contrast is descriptive, not a perception score.')
    html=['<html><head><style>body{background:#202028;color:white;font:16px sans-serif}article{border:1px solid #555;padding:12px;margin:16px 0}table{border-spacing:12px}img{image-rendering:pixelated}.scene{width:192px}.crop{width:230px;max-width:100%}</style></head><body><h1>Nighttime tent, fire and ground audit</h1><p>Six validation references: two each on grass, sand and rock. Original source vs both diffusion versions, with two fixed noise seeds. No training or brightness edits.</p>']
    for index,data_id in enumerate(ids):
        e=data.entries[data_id];labels={f:e[f] for f in ('sky','landform','ground','water','objects')}
        source=render_campsite(labels,e['background_seed'])
        assert np.array_equal(np.asarray(source),originals[index]), 'Source renderer changed; cannot trust part coordinates'
        x,y=source.info['campsite_position']
        boxes=dict(campsite=(max(0,x-6),max(0,y-13),min(64,x+14),min(64,y+4)),
                   tent=(x+1,y-12,min(64,x+13),y-4),fire=(max(0,x-3),y-9,x+4,min(64,y+3)))
        tent_mask=np.zeros((64,64),dtype=bool);x0,y0,x1,y1=boxes['tent'];tent_mask[y0:y1,x0:x1]=True
        tent_mask &= edit[index].numpy()
        region=mask[index].numpy()&~edit[index].numpy()
        records=[]
        source_contrast=mean_region(originals[index],backgrounds[index],tent_mask)
        html.append(f'<article><h2>#{index+1}: night / {e["ground"]} / {e["landform"]}</h2>')
        Image.fromarray(originals[index]).save(out/f'{index+1:02d}_source.png')
        html.append(f'<p>Original full 64x64 target:</p><img class="scene" src="{index+1:02d}_source.png"><p>Left: original. Middle: baseline checkpoint. Right: candidate checkpoint.</p>')
        # Two seeds, three precisely matched crop regions per seed.
        for seed_index,seed in enumerate(seeds):
            html.append(f'<h3>Noise seed {seed}</h3><table><tr><th>Region</th><th>Original</th><th>Baseline</th><th>Refined</th></tr>')
            for part,box in boxes.items():
                html.append(f'<tr><td>{part}</td>')
                for name,array in [('source',originals[index]),('baseline',outputs['baseline'][seed_index][index]),('refined',outputs['refined'][seed_index][index])]:
                    filename=f'{index+1:02d}_{seed}_{part}_{name}.png'
                    Image.fromarray(array).crop(box).save(out/filename)
                    html.append(f'<td><img class="crop" src="{filename}"></td>')
                html.append('</tr>')
            html.append('</table>')
            for name in paths:
                generated=outputs[name][seed_index][index]
                records.append(dict(model=name,seed=seed,ground_mae_255=mean_region(generated,backgrounds[index],region),
                    source_tent_pixel_mae_255=mean_region(generated,originals[index],tent_mask),
                    generated_contrast_on_source_tent_255=mean_region(generated,backgrounds[index],tent_mask),
                    tent_source_edge_strength=source_edge_strength(originals[index],generated,boxes['tent']),
                    fire_source_edge_strength=source_edge_strength(originals[index],generated,boxes['fire'])))
        html.append('</article>')
        report['examples'].append(dict(filename=e['filename'],ground=e['ground'],crops=boxes,
            source_tent_background_contrast_255=source_contrast,measurements=records))
    for name in paths:
        rows=[m for e in report['examples'] for m in e['measurements'] if m['model']==name]
        report.setdefault('summary',{})[name]=dict(ground_mae_255=float(np.mean([m['ground_mae_255'] for m in rows])),
            source_tent_pixel_mae_255=float(np.mean([m['source_tent_pixel_mae_255'] for m in rows])),
            tent_edge_strength=float(np.mean([m['tent_source_edge_strength']['generated'] for m in rows])),
            fire_edge_strength=float(np.mean([m['fire_source_edge_strength']['generated'] for m in rows])))
    report['source_summary']=dict(tent_background_contrast_255=float(np.mean([e['source_tent_background_contrast_255'] for e in report['examples']])),
        tent_edge_strength=float(np.mean([e['measurements'][0]['tent_source_edge_strength']['source'] for e in report['examples']])),
        fire_edge_strength=float(np.mean([e['measurements'][0]['fire_source_edge_strength']['source'] for e in report['examples']])))
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text('\n'.join(html)+'</body></html>')
    # One compact campsite crop sheet for visual inspection, seed 1 only; all
    # seed-2 outputs remain available in the full gallery.
    board=Image.new('RGB',(720,6*236+32),'#202028');draw=ImageDraw.Draw(board)
    draw.text((4,7),'NIGHT CROPS | original / baseline / refined | same seed per row',fill='white')
    for i,e in enumerate(report['examples']):
        box=e['crops']['campsite']
        for col,(name,array) in enumerate([('source',originals[i]),('baseline',outputs['baseline'][0][i]),('refined',outputs['refined'][0][i])]):
            im=Image.fromarray(array).crop(box);scale=min(10,224//im.width,204//im.height)
            xx,yy=col*240+4,32+i*236;draw.text((xx,yy),f'{e["ground"]} #{i+1} {name}',fill='white')
            board.paste(im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST),(xx,yy+23))
    board.save(out/'night_crops.png')
    print(json.dumps(dict(source=report['source_summary'],models=report['summary']),indent=2))
    print(f'Gallery: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
