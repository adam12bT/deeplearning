"""Bounded all-category RGB insertion pilot with explicit rectangular placement."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
import torch.nn.functional as F


class ObjectRGBA(nn.Module):
    def __init__(self):
        super().__init__()
        self.object=nn.Embedding(6,12)
        self.net=nn.Sequential(nn.Conv2d(18,48,3,padding=1),nn.SiLU(),
            nn.Conv2d(48,64,3,padding=2,dilation=2),nn.SiLU(),
            nn.Conv2d(64,64,3,padding=4,dilation=4),nn.SiLU(),
            nn.Conv2d(64,48,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(48,4,1))
    def forward(self,bg,region,objects):
        yy,xx=torch.meshgrid(torch.linspace(-1,1,64,device=bg.device),torch.linspace(-1,1,64,device=bg.device),indexing='ij')
        coords=torch.stack((xx,yy))[None].expand(len(bg),-1,-1,-1)
        emb=self.object(objects)[:,:,None,None].expand(-1,-1,64,64)
        value=self.net(torch.cat((bg,region,coords,emb),1))
        return value[:,:3].tanh(),value[:,3:]


def load(split,count):
    root=Path('dataset_consistency_candidate');rows=json.loads((root/'manifest.json').read_text())
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in rows)
    groups={}
    for e in rows:groups.setdefault(e['matched_group'],[]).append(e)
    names=['none','trees','settlement','campsite','igloo','igloo_trees'];result=[];meta=[]
    for obj in names[1:]:
        candidates=[e for e in rows if e['split']==split and e['objects']==obj]
        for i in range(count):
            e=candidates[i*len(candidates)//count]
            empty=next(r for r in groups[e['matched_group']] if r['objects']=='none')
            def image(row):
                with Image.open(root/row['path']) as im:return torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()/127.5-1
            bg,target=image(empty),image(e);edit=(bg!=target).any(0,keepdim=True)
            coords=edit[0].nonzero();y0,x0=coords.amin(0).tolist();y1,x1=coords.amax(0).tolist()
            region=torch.zeros_like(edit);region[:,max(0,y0-1):min(64,y1+2),max(0,x0-1):min(64,x1+2)]=True
            result.append((bg,target,edit.float(),region.float(),torch.tensor(names.index(obj))))
            meta.append(dict(object=obj,sky=e['sky'],ground=e['ground'],matched_group=e['matched_group'],path=e['path']))
    return [torch.stack([r[k] for r in result]) for k in range(5)],meta


def main():
    torch.set_num_threads(4);torch.manual_seed(741001)
    run=Path('runs/all_objects_rgba_pilot');run.mkdir(exist_ok=False)
    out=Path('checkpoints/all_objects_rgba_pilot');out.mkdir(exist_ok=False)
    def status(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    status(status='loading')
    train,tm=load('train',16);val,vm=load('val',8)
    assert {m['matched_group'] for m in tm}.isdisjoint({m['matched_group'] for m in vm})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=[t.to(device) for t in train];model=ObjectRGBA().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    for step in range(1,801):
        ids=torch.randint(80,(10,),device=device);bg,target,edit,region,obj=[t[ids] for t in train]
        rgb,logits=model(bg,region,obj);alpha=logits.sigmoid()*region
        comp=bg*(1-alpha)+rgb*alpha
        fg=((rgb-target).abs()*edit).sum()/(3*edit.sum().clamp_min(1))
        gate=(F.binary_cross_entropy_with_logits(logits,edit,reduction='none')*region).sum()/region.sum()
        pix=((comp-target).abs()*region).sum()/(3*region.sum())
        edge=sum((torch.diff(comp,dim=d)-torch.diff(target,dim=d)).abs().mean() for d in (2,3))
        loss=fg+gate+pix+edge
        optimizer.zero_grad();loss.backward();optimizer.step()
        if step%100==0:
            print(f'Step {step}/800 | combined loss {loss.item():.5f}',flush=True)
            status(status='training',step=step,max_steps=800)
    model.eval();report=dict(protocol='From-scratch balanced diagnostic: 16 training and 8 validation scenes per category; 800 updates. Original RGB and changed-pixel effect-alpha supervision. Requested object ID supplied. Placement rectangles derived from references: this is conditional insertion evaluation, not autonomous placement. Multiple-tree/settlement layouts may be ambiguous inside rectangles. No snow+campsite training. Existing models unchanged.',train_examples=tm,validation_examples=vm,results={})
    html=['<html><body style="background:#202128;color:white;font-family:Arial"><h1>All-object RGB pilot</h1><p>Background | original target | prediction. Fixed placement rectangles supplied. Separate validation scenes; failures included.</p>']
    for split,batch,metadata in [('train',train,tm),('validation',val,vm)]:
        predictions=[];masks=[]
        with torch.inference_mode():
            for start in range(0,len(metadata),10):
                bg,target,edit,region,obj=[v[start:start+10].to(device) for v in batch]
                rgb,logits=model(bg,region,obj);alpha=(logits>=0)&region.bool()
                pred=torch.where(alpha,rgb,bg)
                assert torch.equal(pred.masked_select(~alpha),bg.masked_select(~alpha))
                predictions.append(pred.cpu());masks.append(alpha.cpu())
        pred=torch.cat(predictions);mask=torch.cat(masks);truth=batch[2].cpu().bool();target=batch[1].cpu()
        mae=((pred-target).abs().mean(1,keepdim=True)*truth).sum((1,2,3))/truth.sum((1,2,3)).clamp_min(1)*127.5
        iou=(mask&truth).sum((1,2,3))/(mask|truth).sum((1,2,3)).clamp_min(1)
        metrics={}
        for name in ['trees','settlement','campsite','igloo','igloo_trees']:
            ids=[i for i,m in enumerate(metadata) if m['object']==name]
            metrics[name]=dict(object_mae_255=float(mae[ids].mean()),alpha_iou=float(iou[ids].mean()))
        report['results'][split]=metrics;print(split,json.dumps(metrics),flush=True)
        # Show every validation example, four examples per category for train.
        shown=list(range(len(metadata))) if split=='validation' else [i for i in range(len(metadata)) if i%16<4]
        board=Image.new('RGB',(768,len(shown)*280),'#202128');draw=ImageDraw.Draw(board)
        for row,i in enumerate(shown):
            draw.text((4,row*280+4),f'{split} | {metadata[i]["object"]} / {metadata[i]["sky"]} / {metadata[i]["ground"]} | IoU {iou[i]:.2f}',fill='white')
            for col,t in enumerate((batch[0][i].cpu(),target[i],pred[i])):
                im=Image.fromarray(((t.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
                board.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,row*280+24))
        board.save(run/f'{split}.png');html.append(f'<h2>{split}</h2><img src="{split}.png" style="max-width:100%;image-rendering:pixelated">')
    torch.save(dict(model_state=model.cpu().state_dict(),objects=['none','trees','settlement','campsite','igloo','igloo_trees']),out/'model.pt')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text(''.join(html)+'</body></html>')
    status(status='completed',gallery=str(run/'index.html'))


if __name__=='__main__':main()
