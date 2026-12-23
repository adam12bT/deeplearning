"""Refine seeded detail hints and material-relative shores, keeping snow+river unseen."""
import hashlib
import json
import random
import argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageChops
import torch
from evaluation.layout_terrain_pilot import dataset,layout,GROUNDS,SKIES
from datasets.generate_compositional import render_scene
from transformer.layout_terrain import LayoutTerrain
from transformer.layout_terrain_details import DetailedTerrain,bank_masks


def detail_map(seed,ground):
    """Geometry-only seeded marks mirror source snow drawing, without RGB colors."""
    g=ground[0].bool().numpy();r=random.Random(seed ^ 7411);arr=np.zeros((4,64,64),dtype=np.float32)
    for _ in range(90):
        x,y=r.randrange(63),r.randrange(30,64)
        if g[y,x]:
            for xx in range(x,min(64,x+r.choice([1,2,3]))):
                if g[y,xx]:
                    kind=r.choice([0,1]);arr[:,y,xx]=0;arr[kind,y,xx]=1
    ground_im=Image.fromarray(g.astype('uint8')*255)
    forbidden=ImageChops.invert(ground_im).filter(ImageFilter.MaxFilter(3))
    for x,y in [(12,49),(48,52),(16,59),(55,45)]:
        if forbidden.crop((x-2,y-3,x+4,y+2)).getbbox():continue
        dark=Image.new('L',(64,64));d=ImageDraw.Draw(dark)
        d.polygon([(x-2,y),(x-1,y-2),(x+2,y-2),(x+3,y)],fill=1)
        bright=Image.new('L',(64,64));ImageDraw.Draw(bright).line((x-1,y-2,x+1,y-2),fill=1)
        dm=np.asarray(dark)>0;bm=np.asarray(bright)>0
        arr[:,dm]=0;arr[2,dm]=1;arr[:,bm]=0;arr[3,bm]=1
    return torch.from_numpy(arr)


def prepare(count,seed):
    batch,metadata=dataset(count,seed)
    details=[]
    for i,m in enumerate(metadata):
        # Generate once on dry canonical terrain, independently of material/water.
        _,_,dry,_=layout(m['seed'],m['sky'],'none')
        details.append(detail_map(m['seed'],dry))
        if m['ground']!='snow':
            labels=dict(sky=m['sky'],landform='mountains',ground=m['ground'],water=m['water'],objects='none')
            rendered=render_scene(labels,m['seed'],clean_edges=True,foreground_space=True,geometry_ground='rock')
            expected=torch.from_numpy((np.asarray(rendered.info['water_mask'])>0).copy())[None].float()
            assert torch.equal(expected,batch[3][i]),'RGB target/layout river mismatch'
            target=torch.from_numpy(np.asarray(rendered).copy()).permute(2,0,1).float()/127.5-1
            batch[6][i]=torch.where((batch[2][i]+batch[3][i]).bool(),target,batch[0][i])
    return batch+[torch.stack(details)],metadata


def objective(model,batch):
    c,w,g,water,sky,ground,target,detail=batch
    pred=model(c,w,g,water,sky,ground,detail)
    inside,outside=bank_masks(water,g);bank=(inside+outside).clamp(0,1)
    def error(mask):return ((pred-target).abs()*mask).sum()/(3*mask.sum().clamp_min(1))
    marks=detail.amax(1,keepdim=True)*g
    ground_loss=error(g);water_loss=error(water*(1-inside));bank_loss=error(bank)
    texture_loss=error(marks);edge=0
    for axis in (2,3):
        pairs=g[:,:,1:,:]*g[:,:,:-1,:] if axis==2 else g[:,:,:,1:]*g[:,:,:,:-1]
        diff=(torch.diff(pred,dim=axis)-torch.diff(target,dim=axis)).abs()
        edge+=(diff*pairs).sum()/(3*pairs.sum().clamp_min(1))
    loss=ground_loss+water_loss+.5*bank_loss+texture_loss+.5*edge
    return loss,dict(ground_mae_255=float(ground_loss.detach()*127.5),water_interior_mae_255=float(water_loss.detach()*127.5),bank_mae_255=float(bank_loss.detach()*127.5),detail_mae_255=float(texture_loss.detach()*127.5))


def main():
    torch.set_num_threads(4);torch.manual_seed(757001)
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='runs/layout_terrain_refined_aligned');parser.add_argument('--out',default='checkpoints/layout_terrain_refined_aligned');args=parser.parse_args()
    run=Path(args.run);run.mkdir(exist_ok=False);out=Path(args.out);out.mkdir(exist_ok=False)
    parent_path=Path('checkpoints/layout_terrain_pilot/best.pt');identity=hashlib.sha256(parent_path.read_bytes()).hexdigest()
    def status(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    status(status='preparing_detail_maps')
    train,tm=prepare(64,756101);val,vm=prepare(16,856101)
    assert not {m['seed'] for m in tm}&{m['seed'] for m in vm}
    assert not any(m['ground']=='snow' and m['water']=='river' for m in tm+vm)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train=[v.to(device) for v in train];val=[v.to(device) for v in val]
    parent=LayoutTerrain().to(device);parent.load_state_dict(torch.load(parent_path,map_location=device,weights_only=True)['model_state'])
    model=DetailedTerrain().to(device);model.warm_start(parent)
    # The old water head is unused in the residual-water path.
    for p in model.water_head.parameters():p.requires_grad_(False)
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0003)
    history=[];best=float('inf');beststep=0;stale=0
    for step in range(1,2401):
        ids=torch.randint(len(tm),(16,),device=device);batch=[x[ids] for x in train]
        loss,_=objective(model,batch);opt.zero_grad();loss.backward();opt.step()
        if step%100==0:
            with torch.inference_mode():value,metrics=objective(model,val)
            history.append(dict(step=step,**metrics));print(history[-1],flush=True)
            if float(value)<best-.00001:
                best=float(value);beststep=step;stale=0;torch.save(dict(model_state=model.state_dict(),step=step),out/'best.pt')
            else:stale+=1
            status(status='training',step=step,max_steps=2400,best_step=beststep)
            if step>=1200 and stale>=6:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state']);model.eval()
    with torch.inference_mode():_,final_metrics=objective(model,val)
    # Compare old/new on exactly the same eight scene seeds and river maps.
    board=Image.new('RGB',(1536,8*280),'#202128');draw=ImageDraw.Draw(board);tests=[]
    for i in range(8):
        sky=SKIES[i%4];seed=956101+i*173;c,w,g,water=layout(seed,sky,'river');_,_,fullground,_=layout(seed,sky,'none');detail=detail_map(seed,fullground)
        c=c[None].to(device).expand(4,-1,-1,-1);w=w[None].to(device).expand(4,-1,-1,-1);g=g[None].to(device).expand(4,-1,-1,-1);water=water[None].to(device).expand(4,-1,-1,-1);detail=detail[None].to(device).expand(4,-1,-1,-1)
        sky_ids=torch.full((4,),i%4,device=device,dtype=torch.long);ground_ids=torch.arange(4,device=device)
        with torch.inference_mode():
            old=parent(c,w,g,water,sky_ids,ground_ids);new=model(c,w,g,water,sky_ids,ground_ids,detail)
            _,water_layers=model.layers(c,w,water,sky_ids,ground_ids,detail)
        inside,_=bank_masks(water,g);interior=water*(1-inside)
        assert torch.equal(new[0].masked_select(interior[0].bool()),new[3].masked_select(interior[3].bool()))
        for k in range(4):
            context=~(g[k].bool()|water[k].bool());assert torch.equal(new[k].masked_select(context),c[k].masked_select(context))
        def image(t):return Image.fromarray(((t.float().permute(1,2,0).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8'))
        draw.text((4,i*280+3),f'{sky} | old snow / refined snow / old grass / refined grass / refined sand / refined rock',fill='white')
        for col,t in enumerate((old[3],new[3],old[0],new[0],new[1],new[2])):board.paste(image(t).resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
        for k,name in enumerate(GROUNDS):image(new[k]).save(run/f'{i+1:02d}_{name}.png')
        tests.append(dict(seed=seed,sky=sky,river_geometry='enforced by supplied masks',water_interior_identical_across_materials=True,context_unchanged=True))
    board.save(run/'comparison.png');board.crop((0,280,1536,560)).save(run/'day_preview.png')
    report=dict(parent=str(parent_path),parent_sha256=identity,best_step=beststep,history=history,validation_metrics=final_metrics,tests=tests,training=tm,validation=vm,
        protocol='Same 448 snow+river-excluded label pairs and 112 familiar validation label pairs as parent, with corrected RGB target geometry. Original generator short-circuits a random cap draw for rock, so material changes could alter mountain/river paths; nonsnow targets now use geometry_ground=rock to match canonical layout. Existing renderer default/artwork unchanged. Every target water mask asserted equal to input water mask. Extra input: four neutral seeded microdetail/stone masks mirroring procedural snow mark geometry, supplied for every material. RGB colors are not copied from a snow target at inference. More conditioning and corrected targets versus baseline, not merely more epochs. Water residual starts from canonical wet RGB; interior is material-independent. Narrow learned shoreline blend derives color from predicted surrounding ground and lighting; no snow+river shoreline target. Hard masks enforce geometry. Sky/mountains copied unchanged. This is procedural-layout-guided learned rendering, not free-running generation. No unseen-combination target used for selection.')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Snow detail and riverbank refinement</h1><p>Same eight supplied layouts. Old snow | refined snow | old grass | refined grass | refined sand | refined rock. Neutral seeded detail maps are additional conditioning. River geometry remains enforced by masks; this is a controlled renderer, not free image generation. Snow+river remains excluded from training.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==identity
    status(status='completed',step=step,best_step=beststep,gallery=str(run/'index.html'));print(run/'index.html',flush=True)


if __name__=='__main__':main()
