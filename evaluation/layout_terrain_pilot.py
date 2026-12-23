"""Small layout/appearance decomposition test; snow+river never trained."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from datasets.generate_compositional import render_scene
from datasets.build_snow_candidate import render_snow
from transformer.layout_terrain import LayoutTerrain


SKIES=['dawn','day','night','sunset'];GROUNDS=['grass','sand','rock','snow']


def tensor(im):return torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/127.5-1


def layout(seed,sky,water):
    labels=dict(sky=sky,landform='mountains',ground='rock',water='none',objects='none')
    dry=render_scene(labels,seed,clean_edges=True,foreground_space=True)
    wet=render_scene({**labels,'water':water},seed,clean_edges=True,foreground_space=True)
    wm=torch.from_numpy((np.asarray(wet.info['water_mask'])>0).copy())[None].float()
    gm=torch.from_numpy((np.asarray(dry.info['ground_mask'])>0).copy())[None].float()*(1-wm)
    return tensor(dry),tensor(wet),gm,wm


def dataset(count,base_seed):
    rows=[];metadata=[]
    for i in range(count):
        sky=SKIES[i%4];seed=base_seed+i*173
        for ground in GROUNDS:
            for water in (('none',) if ground=='snow' else ('none','river')):
                canonical,wet,dry,wm=layout(seed,sky,water)
                labels=dict(sky=sky,landform='mountains',ground=ground,water=water,objects='none')
                target=render_snow(labels,seed) if ground=='snow' else render_scene(labels,seed,clean_edges=True,foreground_space=True)
                rgb=tensor(target)
                # Preserve supplied context; the experiment learns only terrain.
                rgb=torch.where((dry+wm).bool(),rgb,canonical)
                rows.append((canonical,wet,dry,wm,torch.tensor(i%4),torch.tensor(GROUNDS.index(ground)),rgb))
                metadata.append(dict(seed=seed,sky=sky,ground=ground,water=water))
    assert not any(m['ground']=='snow' and m['water']=='river' for m in metadata)
    return [torch.stack([r[k] for r in rows]) for k in range(7)],metadata


def objective(model,batch):
    canonical,wet,dry,water,sky,ground,target=batch
    output=model(canonical,wet,dry,water,sky,ground)
    def mae(mask):return ((output-target).abs()*mask).sum()/(3*mask.sum().clamp_min(1))
    g=mae(dry);w=mae(water)
    region=(dry+water).clamp(0,1);edge=0
    for d in (2,3):
        pairs=(region[:,:,1:,:]*region[:,:,:-1,:]) if d==2 else region[:,:,:,1:]*region[:,:,:,:-1]
        delta=(torch.diff(output,dim=d)-torch.diff(target,dim=d)).abs()
        edge=edge+(delta*pairs).sum()/(3*pairs.sum().clamp_min(1))
    return g+w+.25*edge,g,w


def main():
    torch.set_num_threads(4);torch.manual_seed(756001)
    run=Path('runs/layout_terrain_pilot');run.mkdir(exist_ok=False);out=Path('checkpoints/layout_terrain_pilot');out.mkdir(exist_ok=False)
    def status(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    status(status='building_layout_pairs')
    train,tm=dataset(64,756101);val,vm=dataset(16,856101)
    assert {m['seed'] for m in tm}.isdisjoint({m['seed'] for m in vm})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train=[x.to(device) for x in train];val=[x.to(device) for x in val]
    model=LayoutTerrain().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    best=float('inf');beststep=0;stale=0;history=[]
    for step in range(1,2401):
        ids=torch.randint(len(tm),(16,),device=device);batch=[x[ids] for x in train]
        loss,_,_=objective(model,batch);opt.zero_grad();loss.backward();opt.step()
        if step%100==0:
            with torch.inference_mode():value,g,w=objective(model,val)
            record=dict(step=step,val_ground_mae_255=float(g*127.5),val_water_mae_255=float(w*127.5));history.append(record);print(record,flush=True)
            if float(value)<best-.00001:
                best=float(value);beststep=step;stale=0;torch.save(dict(model_state=model.state_dict(),width=48,step=step),out/'best.pt')
            else:stale+=1
            status(status='training',step=step,max_steps=2400,best_step=beststep)
            if step>=1000 and stale>=5:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state']);model.eval()
    # Fixed fresh layouts: same sky, mountains and river map across materials.
    board=Image.new('RGB',(1280,8*280),'#202128');draw=ImageDraw.Draw(board);records=[]
    for i in range(8):
        sky=SKIES[i%4];seed=956101+i*173;canonical,wet,dry,water=layout(seed,sky,'river')
        c=canonical[None].to(device).expand(4,-1,-1,-1);w=wet[None].to(device).expand(4,-1,-1,-1);g=dry[None].to(device).expand(4,-1,-1,-1);mask=water[None].to(device).expand(4,-1,-1,-1)
        lighting=torch.full((4,),i%4,device=device,dtype=torch.long);materials=torch.arange(4,device=device)
        with torch.inference_mode():
            outputs=model(c,w,g,mask,lighting,materials)
            _,water_layers=model.layers(c,w,mask,lighting,materials)
        assert torch.equal(water_layers[0],water_layers[3]),'Water changed with ground label'
        assert torch.equal(outputs[0].masked_select(mask[0].bool()),outputs[3].masked_select(mask[0].bool()))
        for k in range(4):
            outside=~(g[k].bool()|mask[k].bool());assert torch.equal(outputs[k].masked_select(outside),c[k].masked_select(outside))
        semantic=Image.new('RGB',(64,64),'#25324b');arr=np.asarray(semantic).copy();arr[dry[0].bool().numpy()]=(170,170,140);arr[water[0].bool().numpy()]=(35,120,200)
        draw.text((4,i*280+3),f'{sky} | supplied layout / grass / sand / rock / unseen snow + river',fill='white')
        board.paste(Image.fromarray(arr).resize((256,256),Image.Resampling.NEAREST),(0,i*280+24))
        for k,ground in enumerate(GROUNDS):
            im=Image.fromarray(((outputs[k].float().permute(1,2,0).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8'))
            im.save(run/f'{i+1:02d}_{ground}.png');board.paste(im.resize((256,256),Image.Resampling.NEAREST),((k+1)*256,i*280+24))
        records.append(dict(seed=seed,sky=sky,water_pixels=int(water.sum()),water_identical_across_materials=True,context_unchanged=True))
    board.save(run/'comparison.png');board.crop((0,280,1280,560)).save(run/'day_preview.png')
    report=dict(training=tm,validation=vm,history=history,best_step=beststep,test_layouts=records,
        protocol='448 training pairs on 64 seeded layouts, 112 validation pairs on 16 separate layouts. River on grass/sand/rock; snow only with no water. Target pixels from original renderers; no snow+river target created. Input includes canonical rock RGB with and without water plus supplied binary dry/water masks, coordinates and style controls. Sky/mountains/context copied from canonical input; this is terrain rendering, not full image generation from noise. Ground rendering is independent of river input; water rendering cannot read ground label. Hard region routing enforces layout: retaining water geometry is by construction, not proof of unconstrained compositional generalization. Water appearance and ground appearance are learned. Fixed eight unseen layouts, all shown. Existing models/data/deployment unchanged.')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Explicit layout + learned terrain appearance</h1><p>Supplied layout | grass | sand | rock | snow (unseen river combination). Same geometry in every row. Sky and mountains are copied from canonical procedural input. Separate learned ground/water branches and hard masks enforce river geometry; this is a controlled renderer, not free generation.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    status(status='completed',step=step,best_step=beststep,gallery=str(run/'index.html'));print(run/'index.html',flush=True)


if __name__=='__main__':main()
