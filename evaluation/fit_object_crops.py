"""Native-resolution object-crop diagnostic; no existing checkpoint is replaced."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from datasets.preview_matched_objects import matched_group
from transformer.anchored_rgba import AnchoredRGBA


class CropRGBA(AnchoredRGBA):
    def __init__(self):
        super().__init__()
        self.kind=nn.Embedding(5,8)
        self.net[0]=nn.Conv2d(39,64,3,padding=1)
    def forward(self,bg,crop,sky,kind,size):
        n,_,h,w=crop.shape
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=crop.device),torch.linspace(-1,1,w,device=crop.device),indexing='ij')
        coords=torch.stack((xx,yy))[None].expand(n,-1,-1,-1)
        parts=(crop,coords,self.context(bg).expand(-1,-1,h,w),
               self.sky(sky)[:,:,None,None].expand(-1,-1,h,w),
               self.kind(kind)[:,:,None,None].expand(-1,-1,h,w),
               size[:,:,None,None].expand(-1,-1,h,w))
        value=self.net(torch.cat(parts,1));return value[:,:3].tanh(),value[:,3:]


KINDS=['tree','house','campsite','igloo','snow_tree']


def collect(split,counts=None):
    root=Path('dataset_consistency_candidate');rows=json.loads((root/'manifest.json').read_text())
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in rows)
    groups={}
    for e in rows:groups.setdefault(e['matched_group'],[]).append(e)
    samples=[];meta=[]
    for source in ['trees','settlement','campsite','igloo','igloo_trees']:
        choices=[e for e in rows if e['split']==split and e['objects']==source]
        count=(counts or {}).get(source,16)
        for j in range(count):
            e=choices[j*len(choices)//count];empty=next(r for r in groups[e['matched_group']] if r['objects']=='none')
            def read(row):
                with Image.open(root/row['path']) as im:return torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float()/127.5-1
            bg,target=read(empty),read(e);edit=(bg!=target).any(0)
            boxes=[]
            if source=='campsite':
                c=edit.nonzero();y0,x0=c.amin(0).tolist();y1,x1=c.amax(0).tolist();boxes=[(x0,y0,x1,y1,'campsite')]
            elif e['ground']=='snow':
                variants,_=matched_group({k:e[k] for k in ('sky','landform','ground','water')},e['background_seed'],varied_layouts=True)
                rendered=variants[source]
                assert np.array_equal(np.asarray(rendered),((target.permute(1,2,0).numpy()+1)*127.5).round().astype('uint8'))
                for bi,box in enumerate(rendered.info['placement_boxes']):
                    boxes.append((*box,'igloo' if source in ('igloo','igloo_trees') and bi==0 else 'snow_tree'))
            else:
                # Dry-ground trees/houses are separated by at least fifteen pixels.
                columns=edit.any(0).nonzero().flatten().tolist();clusters=[]
                for x in columns:
                    if not clusters or x-clusters[-1][-1]>2:clusters.append([])
                    clusters[-1].append(x)
                for cluster in clusters:
                    x0,x1=cluster[0],cluster[-1];c=edit[:,x0:x1+1].nonzero();y0=int(c[:,0].min());y1=int(c[:,0].max())
                    boxes.append((x0,y0,x1,y1,'tree' if source=='trees' else 'house'))
            covered=torch.zeros_like(edit)
            for x0,y0,x1,y1,kind in boxes:
                instance=torch.zeros_like(edit);instance[y0:y1+1,x0:x1+1]=edit[y0:y1+1,x0:x1+1]
                if not instance.any():continue
                covered|=instance
                # Tight extent supplies size/position, never the actual silhouette.
                c=instance.nonzero();by,bx=c.amin(0).tolist();ey,ex=c.amax(0).tolist()
                cx=(bx+ex)//2;bottom=ey+2;left=cx-16;top=bottom-24
                assert ex-bx<30 and ey-by<22
                local_target=torch.where(instance[None],target,bg)
                def crop(t):return F.pad(t[None],(32,32,24,24),mode='replicate')[0,:,top+24:top+48,left+32:left+64]
                cb,ct=crop(bg),crop(local_target)
                yy,xx=torch.meshgrid(torch.arange(top,top+24),torch.arange(left,left+32),indexing='ij')
                valid=((yy>=0)&(yy<64)&(xx>=0)&(xx<64))[None]
                ce=(cb!=ct).any(0,keepdim=True)&valid
                assert int(ce.sum())==int(instance.sum())
                samples.append((bg,cb,ct,ce.float(),valid.float(),torch.tensor(['dawn','day','night','sunset'].index(e['sky'])),torch.tensor(KINDS.index(kind)),torch.tensor([(ex-bx+1)/32,(ey-by+1)/24])))
                meta.append(dict(source=source,kind=kind,sky=e['sky'],ground=e['ground'],matched_group=e['matched_group'],path=e['path'],left=left,top=top))
            assert torch.equal(covered,edit),'Unassigned changed pixels'
    return [torch.stack([r[k] for r in samples]) for k in range(8)],meta


@torch.inference_mode()
def assess(model,batch):
    bg,crop,target,edit,valid,sky,kind,size=batch
    rgb,logits=model(bg,crop,sky,kind,size);alpha=(logits>=0)&valid.bool()
    pred=torch.where(alpha,rgb,crop)
    mae=((pred-target).abs().mean(1,keepdim=True)*edit).sum((1,2,3))/edit.sum((1,2,3)).clamp_min(1)*127.5
    truth=edit.bool();iou=(alpha&truth).sum((1,2,3))/(alpha|truth).sum((1,2,3)).clamp_min(1)
    return pred,mae,iou


def main():
    torch.set_num_threads(4);torch.manual_seed(742001)
    run=Path('runs/object_crops_rgba');run.mkdir(exist_ok=False);out=Path('checkpoints/object_crops_rgba');out.mkdir(exist_ok=False)
    def state(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    state(status='preparing_aligned_instances')
    train,tm=collect('train');val,vm=collect('val')
    assert {m['matched_group'] for m in tm}.isdisjoint({m['matched_group'] for m in vm})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');train=[t.to(device) for t in train]
    model=CropRGBA().to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    history=[];best=float('inf');best_step=0
    for step in range(1,3001):
        ids=torch.randperm(len(tm),device=device)[:40];bg,crop,target,edit,valid,sky,kind,size=[v[ids] for v in train]
        rgb,logits=model(bg,crop,sky,kind,size);alpha=logits.sigmoid();comp=rgb*alpha+crop*(1-alpha)
        fg=((rgb-target).abs()*edit).sum()/(3*edit.sum());gate=(F.binary_cross_entropy_with_logits(logits,edit,reduction='none')*valid).sum()/valid.sum()
        pixel=((comp-target).abs()*valid).sum()/(3*valid.sum());edge=sum((torch.diff(comp,dim=d)-torch.diff(target,dim=d)).abs().mean() for d in (2,3))
        loss=fg+gate+pixel+.25*edge;opt.zero_grad();loss.backward();opt.step()
        if step%100==0:
            _,mae,iou=assess(model,train);score=float(mae.mean()+10*(1-iou.mean()))
            history.append(dict(step=step,object_mae_255=float(mae.mean()),alpha_iou=float(iou.mean())))
            print(f'Step {step}/3000 | MAE {mae.mean().item():.3f}/255 | alpha IoU {iou.mean().item():.4f}',flush=True)
            if score<best:
                best=score;best_step=step;torch.save(dict(model_state=model.state_dict(),kinds=KINDS,step=step),out/'best.pt')
            state(status='training',step=step,max_steps=3000,best_step=best_step)
            if step>=1500 and step-best_step>=600:break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state'])
    report=dict(protocol='Native 32x24 crops; original RGB plus effect-alpha; object kind, sky and exact position/size supplied. Train and validation background groups disjoint. Tree/settlement groups and igloo+trees decomposed into individually positioned instances. Target-derived rectangles/extent used for this appearance diagnostic; autonomous placement not evaluated. No snow+campsite training, no tokenizer/diffusion, no existing checkpoints replaced. Best checkpoint selected only by training metrics; validation never selects weights.',best_step=best_step,training_examples=tm,validation_examples=vm,history=history,results={})
    html=['<html><body style="background:#202128;color:white;font-family:Arial"><h1>Aligned object crop training</h1><p>Background crop | original target | model prediction. Exact placement and size supplied. Single-instance appearance test; combined scenes require multiple insertions. No snow+campsite training.</p>']
    for split,batch,meta in [('train',train,tm),('validation',[v.to(device) for v in val],vm)]:
        pred,mae,iou=assess(model,batch);pred=pred.cpu();metrics={}
        for kind in KINDS:
            ids=[i for i,m in enumerate(meta) if m['kind']==kind];metrics[kind]=dict(examples=len(ids),object_mae_255=float(mae[ids].mean()),alpha_iou=float(iou[ids].mean()))
        report['results'][split]=metrics;print(split,json.dumps(metrics),flush=True)
        board=Image.new('RGB',(768,len(meta)*215),'#202128');draw=ImageDraw.Draw(board)
        for i,m in enumerate(meta):
            draw.text((4,i*215+3),f'{split} {i+1} | {m["source"]} -> {m["kind"]} | {m["sky"]}/{m["ground"]} | MAE {mae[i]:.2f} IoU {iou[i]:.3f}',fill='white')
            for col,t in enumerate((batch[1][i].cpu(),batch[2][i].cpu(),pred[i])):
                im=Image.fromarray(((t.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
                board.paste(im.resize((256,192),Image.Resampling.NEAREST),(col*256,i*215+23))
        board.save(run/f'{split}.png');html.append(f'<h2>{split}</h2><img src="{split}.png" style="max-width:100%;image-rendering:pixelated">')
    (run/'index.html').write_text(''.join(html)+'</body></html>');(run/'report.json').write_text(json.dumps(report,indent=2))
    state(status='completed',step=step,best_step=best_step,gallery=str(run/'index.html'))


if __name__=='__main__':main()
