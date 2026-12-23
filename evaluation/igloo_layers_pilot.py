"""Learn a fixed-style igloo silhouette and separate multiplicative contact shadow."""
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from datasets.build_snow_candidate import render_snow


class IglooLayers(nn.Module):
    """Object appearance deliberately cannot read terrain RGB; sky controls lighting."""
    def __init__(self):
        super().__init__();self.sky=nn.Embedding(4,8)
        self.net=nn.Sequential(nn.Conv2d(10,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,6,1))
    def forward(self,sky):
        yy,xx=torch.meshgrid(torch.linspace(-1,1,24,device=sky.device),torch.linspace(-1,1,32,device=sky.device),indexing='ij')
        coord=torch.stack((xx,yy))[None].expand(len(sky),-1,-1,-1)
        v=self.net(torch.cat((coord,self.sky(sky)[:,:,None,None].expand(-1,-1,24,32)),1))
        return v[:,:3].tanh(),v[:,3:4],v[:,4:5],v[:,5:6].sigmoid()*.3
    def insert(self,crop,sky):
        rgb,a,s,strength=self(sky);body=a>=0;shadow=(s>=0)&~body
        shaded=(crop+1)*(1-strength)-1
        return torch.where(body,rgb,torch.where(shadow,shaded,crop)),body,shadow


def data(n,seed):
    rows=[];metadata=[]
    for i in range(n):
        sky=['dawn','day','night','sunset'][i%4]
        labels=dict(sky=sky,landform='mountains' if i%2 else 'plains',ground='snow',water='none',objects='igloo')
        target=render_snow(labels,seed+i*131);bg=render_snow({**labels,'objects':'none'},seed+i*131)
        box=target.info['placement_boxes'][0];x,y=box[0]+8,box[1]+9
        # Semantic geometry mirrors the existing procedural artwork; these masks
        # supervise the model and are never used to composite inference outputs.
        body=Image.new('L',(64,64));d=ImageDraw.Draw(body)
        d.polygon([(x-7,y),(x-6,y-3),(x-4,y-6),(x-2,y-7),(x+2,y-7),(x+5,y-5),(x+7,y-2),(x+7,y)],fill=1)
        d.polygon([(x+3,y),(x+3,y-2),(x+5,y-4),(x+8,y-4),(x+10,y-2),(x+10,y)],fill=1)
        d.line((x+3,y+1,x+10,y+1),fill=1)
        shadow=Image.new('L',(64,64));ImageDraw.Draw(shadow).ellipse((x-8,y-1,x+11,y+2),fill=1)
        left,top=x-15,y-20
        def crop(im):
            a=torch.from_numpy(np.asarray(im).copy())
            if a.ndim==2:a=a[None].float()
            else:a=a.permute(2,0,1).float()/127.5-1
            return F.pad(a[None],(32,32,24,24),mode='replicate')[0,:,top+24:top+48,left+32:left+64]
        cb,ct,bm,sm=crop(bg),crop(target),crop(body),crop(shadow)
        sm=sm*(1-bm)
        # Renderer uses blue paint for snow shadows. A clipped luminance ratio
        # supplies a conservative darkening proxy, not a physical lighting target.
        ratio=((ct+1).mean(0,keepdim=True)/(cb+1).mean(0,keepdim=True).clamp_min(.05)).clamp(.7,1)
        strength=1-ratio
        rows.append((cb,ct,bm,sm,strength,torch.tensor(i%4)))
        metadata.append(dict(seed=seed+i*131,sky=sky,ground='snow'))
    return [torch.stack([r[k] for r in rows]) for k in range(6)],metadata


@torch.inference_mode()
def metrics(model,batch):
    cb,ct,bm,sm,st,sky=batch;rgb,a,s,_=model(sky)
    return dict(body_mae_255=float(((rgb-ct).abs()*bm).sum()/(3*bm.sum())*127.5),
        body_iou=float(((a>=0)&bm.bool()).sum()/((a>=0)|bm.bool()).sum()),
        shadow_iou=float(((s>=0)&sm.bool()).sum()/((s>=0)|sm.bool()).sum()))


def main():
    torch.set_num_threads(4);torch.manual_seed(745001)
    run=Path('runs/igloo_layers_pilot');run.mkdir(exist_ok=False);out=Path('checkpoints/igloo_layers_pilot');out.mkdir(exist_ok=False)
    train,tm=data(64,745101);val,vm=data(32,845101)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train=[v.to(device) for v in train];val=[v.to(device) for v in val]
    model=IglooLayers().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    best=float('inf');beststep=0;history=[]
    for step in range(1,1601):
        cb,ct,bm,sm,st,sky=train;rgb,a,s,strength=model(sky)
        fg=((rgb-ct).abs()*bm).sum()/(3*bm.sum())
        gates=F.binary_cross_entropy_with_logits(a,bm)+F.binary_cross_entropy_with_logits(s,sm)
        edges=sum((torch.diff(rgb*bm,dim=d)-torch.diff(ct*bm,dim=d)).abs().mean() for d in (2,3))
        shadow=((strength-st).abs()*sm).sum()/sm.sum()
        loss=fg+gates+.5*edges+.2*shadow;opt.zero_grad();loss.backward();opt.step()
        if step%100==0:
            m=metrics(model,train);score=m['body_mae_255']+10*(1-m['body_iou']);history.append(dict(step=step,**m))
            if score<best:best=score;beststep=step;torch.save(dict(model_state=model.state_dict(),step=step),out/'best.pt')
            (run/'status.json').write_text(json.dumps(dict(status='training',step=step,max_steps=1600)))
            print(step,m,flush=True)
            if m['body_mae_255']<.8 and m['body_iou']>.999 and m['shadow_iou']>.999:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state'])
    report=dict(protocol='64 original snow-only examples; 32 separate familiar validation backgrounds. Semantic dome/entrance mask and separate contact-shadow mask derived from existing renderer geometry. Learned object head receives local coordinates and sky ONLY; cannot copy terrain texture. One canonical native igloo design/scale, explicit position; intentionally narrower than general image-conditioned object synthesis. Shadow is learned neutral darkening with a clipped renderer luminance-ratio proxy. No sand/rock igloos in training, no source sprite/mask at inference. Best weights selected on training only.',training=tm,validation=vm,history=history,validation_metrics=metrics(model,val),best_step=beststep)
    # Same eight dry-transfer backgrounds and crop positions as the earlier test.
    prior=Path('runs/igloo_dry_crop_transfer');entries=json.loads((prior/'report.json').read_text())['examples']
    board=Image.new('RGB',(1024,8*280),'#202128');draw=ImageDraw.Draw(board)
    model=model.cpu()
    for i,e in enumerate(entries):
        bgim=Image.open(prior/f'{i+1:02d}_background.png').convert('RGB');old=Image.open('runs/igloo_crop_refinement/dry_transfer/'+f'{i+1:02d}_igloo.png').convert('RGB')
        bg=torch.from_numpy(np.asarray(bgim).copy()).permute(2,0,1).float()/127.5-1
        l,t,r,b=e['crop'];crop=bg[:,t:b,l:r][None]
        with torch.inference_mode():pred,body,shadow=model.insert(crop,torch.tensor([i//2]))
        result=bg.clone();result[:,t:b,l:r]=pred[0]
        changed=torch.zeros((64,64),dtype=torch.bool);changed[t:b,l:r]=(body|shadow)[0,0]
        assert torch.equal(result[:,~changed],bg[:,~changed])
        image=Image.fromarray(((result.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'));image.save(run/f'{i+1:02d}_igloo.png')
        detail=image.crop((l,t,r,b)).resize((256,192),Image.Resampling.NEAREST)
        draw.text((4,i*280+3),f'{e["sky"]}/{e["ground"]} | background / previous / separate object+shadow / detail',fill='white')
        for col,im in enumerate((bgim,old,image)):board.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
        board.paste(detail,(768,i*280+48))
    board.save(run/'comparison.png');board.crop((0,560,1024,1120)).save(run/'day_preview.png')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Igloo silhouette and contact shadow</h1><p>Same sand/rock backgrounds and positions. Background | previous image-conditioned model | learned object + separate shadow | detail. No dry-ground igloo training. New model deliberately learns a single canonical igloo design from sky and coordinates; it is not unrestricted object invention.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    (run/'status.json').write_text(json.dumps(dict(status='completed',step=step,best_step=beststep)))
    print(report['validation_metrics'],flush=True)


if __name__=='__main__':main()
