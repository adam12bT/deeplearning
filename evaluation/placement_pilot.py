"""Image-only dry-ground learning followed by explicit full-footprint placement."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from datasets.generate_compositional import render_scene
from datasets.build_snow_candidate import render_snow
from transformer.anchored_rgba import AnchoredRGBA


class GroundPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.SiLU(),
            nn.Conv2d(24,32,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=4,dilation=4),nn.SiLU(),
            nn.Conv2d(32,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,1,1))
    def forward(self,x):return self.net(x)


def data(count, seed, snow=False):
    rng=np.random.default_rng(seed); images=[]; masks=[]; meta=[]
    for i in range(count):
        labels=dict(sky=['dawn','day','night','sunset'][i%4],
            landform=['plains','mountains','volcano'][int(rng.integers(3))],
            ground=['grass','sand','rock'][int(rng.integers(3))],
            water=['none','river','lake','ocean'][int(rng.integers(4))],objects='none')
        scene_seed=seed+i*113
        if snow:
            labels.update(ground='snow',landform=['plains','mountains'][i%2],water=['none','frozen_lake'][(i//4)%2])
            im=render_snow(labels,scene_seed)
        else:im=render_scene(labels,scene_seed,clean_edges=True,foreground_space=True)
        images.append(torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/127.5-1)
        masks.append(torch.from_numpy(((np.asarray(im.info['ground_mask'])>0)&(np.asarray(im.info['water_mask'])==0)).copy()))
        meta.append(dict(**labels,seed=scene_seed))
    return torch.stack(images),torch.stack(masks)[:,None].float(),meta


def scores(dry):
    # Camp footprint x-5..x+12, y-12..y+2, plus one-pixel buffer.
    # Every pixel in this rectangle must be safe. Padded outside is unsafe.
    forbidden=F.pad(1-dry,(6,13,13,3),value=1)
    return 1-F.max_pool2d(forbidden,(17,20),stride=1)


def choose(probability):
    safe=scores(probability)
    # Prefer a high-confidence interior spot; no ground-truth mask is used here.
    ys,xs=torch.meshgrid(torch.arange(64,device=safe.device),torch.arange(64,device=safe.device),indexing='ij')
    tie=1e-5*(1-((xs-31.5).square()+(ys-50).square())/8192)
    ids=(safe[:,0]+tie).flatten(1).argmax(1)
    return ids//64,ids%64,safe.flatten(1).gather(1,ids[:,None])[:,0]


@torch.inference_mode()
def evaluate(model,batch,device):
    images,truth,_=batch
    probability=torch.cat([model(x.to(device)).sigmoid().cpu() for x in images.split(32)])
    y,x,confidence=choose(probability)
    actual=scores(truth)[:,0]; idx=torch.arange(len(images));exists=actual.flatten(1).amax(1)>0
    safe=actual[idx,y,x]>.999
    rng=torch.Generator().manual_seed(740901)
    rx=torch.randint(6,51,(len(images),),generator=rng);ry=torch.randint(40,61,(len(images),),generator=rng)
    result=dict(examples=len(images),safe_placement_rate=float(safe.float().mean()),
        feasible_examples=int(exists.sum()),safe_rate_when_feasible=float(safe[exists].float().mean()),
        fixed_anchor_safe_rate=float((actual[:,55,30]>.999).float().mean()),
        random_anchor_safe_rate=float((actual[idx,ry,rx]>.999).float().mean()),
        rejected_by_confidence=int((confidence<.9).sum()),
        note='Raw top-ranked placement scored for every image, including low-confidence cases; safety measured with withheld renderer masks. No inference-time ground-truth filtering.')
    return result,probability,(y,x,confidence),safe


def main():
    torch.manual_seed(740001);torch.set_num_threads(4)
    run=Path('runs/placement_pilot');run.mkdir(exist_ok=False)
    out=Path('checkpoints/placement_pilot');out.mkdir(exist_ok=False)
    def status(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    status(status='building_training_and_separate_tests')
    train=data(384,740101);val=data(128,840101);snow=data(128,940101,True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=GroundPredictor().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    images,truth=train[:2];images=images.to(device);truth=truth.to(device)
    for step in range(1,601):
        ids=torch.randint(len(images),(24,),device=device)
        logits=model(images[ids]);loss=F.binary_cross_entropy_with_logits(logits,truth[ids])
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%100==0:
            print(f'Step {step}/600 | ground segmentation BCE {loss.item():.5f}',flush=True)
            status(status='training',step=step,max_steps=600)
    model.eval();report=dict(protocol='384 nonsnow procedural training backgrounds; 128 separate familiar and 128 snow test backgrounds. Frozen final step, no validation-based selection. CNN learns dry-ground segmentation from RGB. Deterministic footprint scoring handles requested campsite dimensions; other object types not tested. No snow training or diffusion changes.',training=train[2],tests={})
    editor_checkpoint=torch.load('checkpoints/anchored_rgba_pilot/model.pt',map_location='cpu',weights_only=True)
    editor=AnchoredRGBA(**editor_checkpoint['config']).eval();editor.load_state_dict(editor_checkpoint['model_state'])
    html=['<html><body style="background:#202128;color:white;font-family:Arial"><h1>Learned placement pilot</h1><p>Image + predicted position | predicted dry-ground map | inserted campsite. First sixteen fixed examples per test shown, including failures. Red box means placement violated the withheld reference mask. Every test case is scored in report.json.</p>']
    for name,batch in [('familiar',val),('snow',snow)]:
        metrics,probability,(yy,xx,confidence),safe=evaluate(model,batch,device)
        report['tests'][name]=dict(**metrics,examples_detail=[dict(**m,x=int(x),y=int(y),confidence=float(c),safe=bool(s)) for m,x,y,c,s in zip(batch[2],xx,yy,confidence,safe)])
        board=Image.new('RGB',(768,16*280),'#202128');draw=ImageDraw.Draw(board)
        for i in range(16):
            bg=batch[0][i];x,y=int(xx[i]),int(yy[i]);anchor=Image.fromarray(((bg.permute(1,2,0).numpy()+1)*127.5).round().astype('uint8'))
            crop=F.pad(bg[None],(24,24,20,20),mode='replicate')[:,:,y-14+20:y+6+20,x-8+24:x+16+24]
            sky=['dawn','day','night','sunset'].index(batch[2][i]['sky'])
            with torch.inference_mode():pred,_=editor.composite(bg[None],crop,torch.tensor([sky]))
            output=bg.clone()
            for cy in range(20):
                for cx in range(24):
                    if 0<=y-14+cy<64 and 0<=x-8+cx<64:output[:,y-14+cy,x-8+cx]=pred[0,:,cy,cx]
            inserted=Image.fromarray(((output.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
            ImageDraw.Draw(anchor).rectangle((x-5,y-12,x+12,y+2),outline='lime' if safe[i] else 'red')
            heat=Image.fromarray((probability[i,0].numpy()*255).astype('uint8')).convert('RGB')
            draw.text((4,i*280+4),f'{name} {i+1} | {batch[2][i]["sky"]} / {batch[2][i]["water"]} | safe={bool(safe[i])} | confidence={confidence[i]:.3f}',fill='white')
            for col,im in enumerate((anchor,heat,inserted)):board.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
            inserted.save(run/f'{name}_{i+1:02d}.png')
        board.save(run/f'{name}.png');html.append(f'<h2>{name}: {metrics["safe_placement_rate"]:.1%} safe</h2><img src="{name}.png" style="max-width:100%;image-rendering:pixelated">')
        print(name,json.dumps(metrics),flush=True)
    torch.save(dict(model_state=model.state_dict(),footprint=dict(left=5,right=12,top=12,bottom=2,buffer=1)),out/'model.pt')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text(''.join(html)+'</body></html>')
    status(status='completed',gallery=str(run/'index.html'))


if __name__=='__main__':main()
