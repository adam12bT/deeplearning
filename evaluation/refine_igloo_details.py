"""RGB-only residual detail head; frozen silhouette and contact-shadow predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
from evaluation.igloo_layers_pilot import IglooLayers,data,metrics


class DetailedIgloo(IglooLayers):
    def __init__(self):
        super().__init__()
        self.detail=nn.Sequential(nn.Conv2d(64,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,3,1))
        nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)
    def forward(self,sky):
        rgb,a,s,strength=super().forward(sky)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,24,device=sky.device),torch.linspace(-1,1,32,device=sky.device),indexing='ij')
        inputs=torch.cat((torch.stack((xx,yy))[None].expand(len(sky),-1,-1,-1),self.sky(sky)[:,:,None,None].expand(-1,-1,24,32)),1)
        features=self.net[:-1](inputs).detach()
        rgb=torch.tanh(torch.atanh(rgb.clamp(-.999999,.999999))+self.detail(features))
        return rgb,a,s,strength


def interior_edges(rgb,target,body):
    losses=[]
    for d in (2,3):
        pred=torch.diff(rgb,dim=d);truth=torch.diff(target,dim=d)
        inside=(body[:,:,1:,:]*body[:,:,:-1,:]) if d==2 else (body[:,:,:,1:]*body[:,:,:,:-1])
        weight=inside*(1+3*(truth.abs().amax(1,keepdim=True)>.025))
        losses.append(((pred-truth).abs()*weight).sum()/(3*weight.sum().clamp_min(1)))
    return sum(losses)/2


def main():
    torch.set_num_threads(4);torch.manual_seed(746001)
    run=Path('runs/igloo_detail_refinement');run.mkdir(exist_ok=False)
    out=Path('checkpoints/igloo_detail_refinement');out.mkdir(exist_ok=False)
    parent=Path('checkpoints/igloo_layers_pilot/best.pt');identity=hashlib.sha256(parent.read_bytes()).hexdigest()
    train,tm=data(64,745101);val,vm=data(32,845101)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train=[v.to(device) for v in train];val=[v.to(device) for v in val]
    base=IglooLayers().to(device);base.load_state_dict(torch.load(parent,map_location=device,weights_only=True)['model_state']);base.eval()
    model=DetailedIgloo().to(device);missing=model.load_state_dict(base.state_dict(),strict=False)
    assert all(k.startswith('detail.') for k in missing.missing_keys) and not missing.unexpected_keys
    for name,p in model.named_parameters():p.requires_grad_(name.startswith('detail.'))
    with torch.inference_mode():
        original=base(val[-1]);initial=model(val[-1])
        assert torch.allclose(original[0],initial[0],atol=1e-6)
    opt=torch.optim.Adam(model.detail.parameters(),lr=.0005)
    def measure(batch):
        cb,target,body,shadow,strength,sky=batch
        rgb,a,s,k=model(sky)
        pixel=((rgb-target).abs()*body).sum()/(3*body.sum())
        edge=interior_edges(rgb,target,body)
        return pixel+edge,pixel,edge
    history=[];best=float('inf');beststep=0
    for step in range(1,1201):
        loss,pixel,edge=measure(train);opt.zero_grad();loss.backward();opt.step()
        if step%100==0:
            with torch.inference_mode():value,p,e=measure(train)
            record=dict(step=step,body_mae_255=float(p*127.5),interior_edge_mae_255=float(e*127.5));history.append(record)
            print(record,flush=True)
            if float(value)<best:best=float(value);beststep=step;torch.save(dict(model_state=model.state_dict(),step=step,parent_sha256=identity),out/'best.pt')
            (run/'status.json').write_text(json.dumps(dict(status='training',step=step,max_steps=1200,best_step=beststep)))
            if step-beststep>=400:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state'])
    with torch.inference_mode():
        before=base(val[-1]);after=model(val[-1])
        assert all(torch.equal(before[k],after[k]) for k in (1,2,3)), 'Masks or shadow changed'
        before_metrics=metrics(base,val);after_metrics=metrics(model,val)
        before_metrics['interior_edge_mae_255']=float(interior_edges(before[0],val[1],val[2])*127.5)
        after_metrics['interior_edge_mae_255']=float(interior_edges(after[0],val[1],val[2])*127.5)
    def image(t):return Image.fromarray(((t.detach().cpu().permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
    board=Image.new('RGB',(1024,4*215),'#202128');draw=ImageDraw.Draw(board)
    for i in range(4):
        body=val[2][i].bool();bg=val[0][i]
        source=torch.where(body,val[1][i],bg);old=torch.where(body,before[0][i],bg);new=torch.where(body,after[0][i],bg)
        error=(after[0][i]-val[1][i]).abs().mean(0).cpu().numpy()*127.5
        heat=np.zeros((24,32,3),dtype='uint8');heat[:,:,0]=np.minimum(255,error*12)*body[0].cpu().numpy()
        draw.text((3,i*215+3),f'{vm[i]["sky"]} | source body / previous / refined / error (12x amplified)',fill='white')
        for col,im in enumerate((image(source),image(old),image(new),Image.fromarray(heat))):board.paste(im.resize((256,192),Image.Resampling.NEAREST),(col*256,i*215+23))
    board.save(run/'details.png')
    prior=Path('runs/igloo_dry_crop_transfer');entries=json.loads((prior/'report.json').read_text())['examples']
    dryboard=Image.new('RGB',(1024,8*280),'#202128');d=ImageDraw.Draw(dryboard)
    model=model.cpu()
    for i,entry in enumerate(entries):
        bgim=Image.open(prior/f'{i+1:02d}_background.png').convert('RGB');old=Image.open(Path('runs/igloo_layers_pilot')/f'{i+1:02d}_igloo.png').convert('RGB')
        bg=torch.from_numpy(np.asarray(bgim).copy()).permute(2,0,1).float()/127.5-1
        l,t,r,b=entry['crop']
        with torch.inference_mode():pred,body,shadow=model.insert(bg[None,:,t:b,l:r],torch.tensor([i//2]))
        output=bg.clone();output[:,t:b,l:r]=pred[0]
        active=torch.zeros(64,64,dtype=torch.bool);active[t:b,l:r]=(body|shadow)[0,0]
        assert torch.equal(output[:,~active],bg[:,~active])
        im=image(output);im.save(run/f'{i+1:02d}_igloo.png')
        d.text((4,i*280+3),f'{entry["sky"]}/{entry["ground"]} | background / previous / detail refinement / detail',fill='white')
        for col,pic in enumerate((bgim,old,im)):dryboard.paste(pic.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
        dryboard.paste(im.crop((l,t,r,b)).resize((256,192),Image.Resampling.NEAREST),(768,i*280+48))
    dryboard.save(run/'dry_transfer.png');dryboard.crop((0,560,1024,1120)).save(run/'day_preview.png')
    report=dict(parent=str(parent),parent_sha256=identity,protocol='RGB-only residual head; all parent weights frozen. Signed internal-edge and body RGB losses. Silhouette, shadow mask and shadow strength verified bit-identical. Same 64 snow-only training and 32 familiar validation scenes; one canonical design, explicit anchor, no sand/rock training. Training loss selects checkpoint. Internal edge metrics compare adjacent pixels inside semantic body, not outer contour.',best_step=beststep,history=history,before=before_metrics,after=after_metrics)
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Igloo internal details</h1><p>Source | previous | refined | amplified error. Native pixel art enlarged with nearest-neighbor. Same fixed design and silhouette; no sand/rock training.</p><img src="details.png" style="max-width:100%"><h2>Same eight dry-ground transfer scenes</h2><img src="dry_transfer.png" style="max-width:100%"></body></html>')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==identity
    (run/'status.json').write_text(json.dumps(dict(status='completed',step=step,best_step=beststep)))
    print(json.dumps(dict(before=before_metrics,after=after_metrics)),flush=True)


if __name__=='__main__':main()
