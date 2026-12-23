"""Same scenes/seeds; measure unnecessary ground and rectangular-boundary edits."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from training.train_diffusion_inserter import RGBCampsitePairs
from transformer.diffusion_inserter import DiffusionInserter


def preservation_metrics(prediction,background,target,mask,edit):
    error=(prediction-background).abs().mean(1)*127.5
    ground=mask&~edit
    eroded=F.avg_pool2d(mask[:,None].float(),5,1,2)[:,0]>=.999
    boundary=ground&~eroded
    def mean(values,region):
        return ((values*region).sum((1,2))/region.sum((1,2)).clamp_min(1)).tolist()
    return dict(unchanged_ground_mae_255=mean(error,ground),
                inner_boundary_mae_255=mean(error,boundary),
                object_region_target_mae_255=mean((prediction-target).abs().mean(1)*127.5,edit))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate')
    parser.add_argument('--baseline',default='checkpoints/diffusion_insertion_pilot/best.pt')
    parser.add_argument('--out',default='runs/diffusion_ground_baseline');args=parser.parse_args()
    torch.set_num_threads(4);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=RGBCampsitePairs('val');ids=[i*len(data)//6 for i in range(6)]
    rows=[data[i] for i in ids]
    bg,target,mask,edit,obj=[torch.stack([r[j] for r in rows]).to(device) for j in range(5)]
    paths={'baseline':args.baseline}
    if args.candidate:paths['refined']=args.candidate
    predictions={};measurements={};model_epochs={}
    for name,path in paths.items():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=DiffusionInserter(**checkpoint['config']).to(device).eval();model.load_state_dict(checkpoint['model_state'])
        predictions[name]=[];measurements[name]=[];model_epochs[name]=checkpoint['epoch']
        for seed in (737201,737202):
            pred=model.sample(bg,mask,obj,seed)
            predictions[name].append(pred.cpu());measurements[name].append(preservation_metrics(pred,bg,target,mask,edit))
            assert torch.equal(pred.masked_select(~mask[:,None]),bg.masked_select(~mask[:,None]))
        print(f'Measured {name} on six validation contexts, two seeds',flush=True)
    summary={name:{key:float(torch.tensor([r[key] for r in records]).mean()) for key in records[0]}
             for name,records in measurements.items()}
    report=dict(summary=summary,per_seed=measurements,epochs=model_epochs,paths=paths,seeds=[737201,737202],
        filenames=[data.entries[i]['filename'] for i in ids],outside_mask_unchanged=True,
        limitation='Small previously inspected development probe. Ground masks use actual reference edit footprints for scoring only. Different valid object placement can affect error; preserving ground by deleting the object is not success. No target silhouette used during sampling.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    cols=2+len(paths);board=Image.new('RGB',(cols*268,12*286+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((5,8),'Same scenes / same noise seeds | background / reference / baseline'+(' / candidate refinement' if args.candidate else ''),fill='white')
    for seed_index,seed in enumerate((737201,737202)):
        for i in range(6):
            row=seed_index*6+i;e=data.entries[ids[i]]
            images=[('background',bg[i].cpu()),('reference',target[i].cpu())]
            images += [(name,predictions[name][seed_index][i]) for name in paths]
            for col,(name,image) in enumerate(images):
                pixels=((image+1)*127.5).clamp(0,255).round().byte().permute(1,2,0).numpy()
                im=Image.fromarray(pixels);im.save(out/f'{row+1:02d}_{name}.png')
                x,y=col*268,36+row*286
                draw.text((x+3,y+2),f'{e["sky"]}/{e["ground"]} {name}',fill='white')
                draw.text((x+3,y+15),f'noise seed {seed}',fill='white')
                board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+28))
    board.save(out/'comparison.png')
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Diffusion ground preservation</h1><p>All twelve outputs from six familiar backgrounds and two fixed noise seeds. Same rectangle and sampler for both models; no feathering or postprocessing. Judge object presence as well as ground seams.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(json.dumps(summary,indent=2));print(f'Gallery: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
