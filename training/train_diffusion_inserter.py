"""RGB campsite inpainting pilot from paired original images, no token targets."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from torch.utils.data import Dataset,DataLoader
from transformer.diffusion_inserter import DiffusionInserter


class RGBCampsitePairs(Dataset):
    def __init__(self,split,include_tent=False):
        self.include_tent=include_tent;self.tents=[]
        root=Path('dataset_consistency_candidate')
        schema=json.loads((root/'schema.json').read_text());rows=json.loads((root/'manifest.json').read_text())
        if any(e['ground']=='snow' and e['objects']=='campsite' for e in rows):raise ValueError('Unseen target leaked')
        groups={}
        for e in rows:groups.setdefault(e['matched_group'],[]).append(e)
        self.entries=[];self.backgrounds=[];self.targets=[];self.masks=[];self.edits=[]
        for group in groups.values():
            if len({e['split'] for e in group})!=1:raise ValueError('Background-group leakage')
            matches=[e for e in group if e['split']==split and e['objects']=='campsite']
            for e in matches:
                if any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules']):
                    raise ValueError('Reserved combination in training or validation')
                empty=next(r for r in group if r['objects']=='none')
                with Image.open(root/empty['path']) as im:bg=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1)
                with Image.open(root/e['path']) as im:target=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1)
                edit=(bg!=target).any(0);coords=edit.nonzero()
                y0,x0=coords.amin(0).tolist();y1,x1=coords.amax(0).tolist()
                mask=torch.zeros((64,64),dtype=torch.bool)
                mask[max(0,y0-2):min(64,y1+3),max(0,x0-2):min(64,x1+3)]=True
                self.entries.append(e);self.backgrounds.append(bg);self.targets.append(target)
                self.masks.append(mask);self.edits.append(edit)
                if include_tent:
                    from datasets.build_campsite_candidate import render_campsite
                    labels={f:e[f] for f in schema['condition_fields']}
                    rendered=render_campsite(labels,e['background_seed'])
                    if not np.array_equal(np.asarray(rendered),target.permute(1,2,0).numpy()):
                        raise ValueError('Renderer/source mismatch; tent coordinates untrusted')
                    x,y=rendered.info['campsite_position']
                    tent=Image.new('L',(64,64))
                    ImageDraw.Draw(tent).polygon([(x+1,y-5),(x+6,y-12),(x+12,y-5)],fill=1)
                    self.tents.append(torch.from_numpy(np.asarray(tent).copy()).bool())
        self.backgrounds=torch.stack(self.backgrounds);self.targets=torch.stack(self.targets)
        self.masks=torch.stack(self.masks);self.edits=torch.stack(self.edits)
        if include_tent:self.tents=torch.stack(self.tents)

    def __len__(self):return len(self.entries)

    def __getitem__(self,index):
        result=(self.backgrounds[index].float()/127.5-1,self.targets[index].float()/127.5-1,
                self.masks[index],self.edits[index],torch.tensor(3))
        return (*result,self.tents[index]) if self.include_tent else result


def background_preservation(x0,background,mask,edit,time,alpha_bar):
    eligible=(alpha_bar[time]>=.1)[:,None,None]
    ground=mask&~edit&eligible
    eroded=torch.nn.functional.avg_pool2d(mask[:,None].float(),5,1,2)[:,0]>=.999
    boundary=ground&~eroded
    error=(x0-background).abs().mean(1)
    def average(region):
        return ((error*region).sum((1,2))/region.sum((1,2)).clamp_min(1)).mean()
    return average(ground),average(boundary)


def foreground_fidelity(x0,target,mask,edit,time,alpha_bar):
    eligible=(alpha_bar[time]>=.3)[:,None,None]
    active=mask&edit&eligible
    error=(x0-target).abs().mean(1)
    pixel=((error*active).sum((1,2))/active.sum((1,2)).clamp_min(1)).mean()
    # Include a one-pixel margin to penalize invented edges/halos as well as
    # missing true edges. Match signed RGB differences, not just magnitudes.
    roi=(torch.nn.functional.max_pool2d(edit[:,None].float(),3,1,1)[:,0]>0)&mask&eligible
    clean=torch.where(mask[:,None],x0,target)
    values=[]
    for axis in (2,3):
        predicted=torch.diff(clean,dim=axis);reference=torch.diff(target,dim=axis)
        pairs=(roi[:,1:,:]|roi[:,:-1,:]) if axis==2 else (roi[:,:,1:]|roi[:,:,:-1])
        edge_weight=1+2*(reference.abs().amax(1)>.05).float()
        weights=pairs.float()*edge_weight
        delta=(predicted-reference).abs().mean(1)
        values.append(((delta*weights).sum((1,2))/weights.sum((1,2)).clamp_min(1)).mean())
    return pixel,torch.stack(values).mean()


def diffusion_loss(model,batch,device,generator=None,preservation_weight=0.,foreground_weight=0.,edge_weight=0.,tent_weight=0.):
    bg,target,mask,edit,objects=[x.to(device) for x in batch[:5]]
    time=torch.randint(model.steps,(len(bg),),device=device,generator=generator)
    noise=torch.randn(target.shape,device=device,generator=generator)
    noisy=model.corrupt(target,bg,mask,time,noise)
    predicted=model(noisy,bg,mask,objects,time)
    weights=mask.float()*(1+3*edit.float())
    loss=(((predicted-noise).square()*weights[:,None]).sum((1,2,3))/(3*weights.sum((1,2)))).mean()
    if preservation_weight or foreground_weight or edge_weight or tent_weight:
        bar=model.alpha_bar[time][:,None,None,None]
        x0=(noisy-(1-bar).sqrt()*predicted)/bar.sqrt()
        if preservation_weight:
            ground,boundary=background_preservation(x0,bg,mask,edit,time,model.alpha_bar)
            loss=loss+preservation_weight*(ground+2*boundary)
        if foreground_weight or edge_weight:
            pixels,edges=foreground_fidelity(x0,target,mask,edit,time,model.alpha_bar)
            loss=loss+foreground_weight*pixels+edge_weight*edges
        if tent_weight:
            if len(batch)<6:raise ValueError('Tent supervision missing')
            tent_pixels,tent_edges=foreground_fidelity(x0,target,mask,batch[5].to(device),time,model.alpha_bar)
            loss=loss+tent_weight*(tent_pixels+tent_edges)
    return loss


def main():
    torch.set_num_threads(4);torch.manual_seed(737101)
    run=Path('runs/diffusion_insertion_pilot');out=Path('checkpoints/diffusion_insertion_pilot')
    run.mkdir(exist_ok=False);out.mkdir(exist_ok=False)
    def status(stage,**extra):(run/'status.json').write_text(json.dumps(dict(status=stage,**extra),indent=2))
    status('loading_original_rgb_pairs')
    train=RGBCampsitePairs('train');val=RGBCampsitePairs('val')
    # Fixed familiar validation subset evenly spans the existing ordered pairs.
    ids=[i*len(val)//128 for i in range(128)]
    train_loader=DataLoader(train,batch_size=16,shuffle=True)
    val_loader=DataLoader(torch.utils.data.Subset(val,ids),batch_size=16)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DiffusionInserter().to(device);ema=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.001)
    protocol=dict(model='Pixel-space conditional DDPM U-Net',steps=100,width=32,seed=737101,
        epochs=8,patience=3,batch_size=16,lr=.0002,ema_decay=.995,train_pairs=len(train),val_pairs=len(ids),
        manifest_sha256=hashlib.sha256(Path('dataset_consistency_candidate/manifest.json').read_bytes()).hexdigest(),
        note='Original RGB, no tokenizer. Campsite-only pilot; other object labels not trained. Paired background/mask/object conditioning; noise only in mask. Target-derived padded rectangles. Snow+campsite excluded. Familiar free-running samples required before transfer.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'Device {device}; parameters {sum(p.numel() for p in model.parameters()):,}; train={len(train)} val={len(ids)}; diffusion steps=100',flush=True)
    best=float('inf');stale=0;history=[]
    for epoch in range(1,9):
        status('running',epoch=epoch,max_epochs=8);model.train();total=0.;count=0
        for step,batch in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True);loss=diffusion_loss(model,batch,device)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            with torch.no_grad():
                for averaged,current in zip(ema.parameters(),model.parameters()):averaged.lerp_(current,.005)
            total+=float(loss.detach())*len(batch[0]);count+=len(batch[0])
            if step%100==0:print(f'  train {step}/{len(train_loader)} | noise loss {total/count:.5f}',flush=True)
        ema.eval();generator=torch.Generator(device=device).manual_seed(737102);validation=0.;n=0
        with torch.inference_mode():
            for batch in val_loader:
                value=diffusion_loss(ema,batch,device,generator)
                validation+=float(value)*len(batch[0]);n+=len(batch[0])
        validation/=n;improved=validation<best
        if improved:best=validation;stale=0
        else:stale+=1
        history.append(dict(epoch=epoch,train_noise_loss=total/count,val_noise_loss=validation))
        bundle=dict(model_type='rgb_diffusion_inserter_v1',config=dict(steps=100,width=32),epoch=epoch,
            model_state=ema.state_dict(),raw_model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),
            protocol=protocol,val_noise_loss=validation)
        torch.save(bundle,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        if improved:torch.save(bundle,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch}/8 | train noise {total/count:.5f} | val noise {validation:.5f} | {"new best" if improved else "no improvement"}',flush=True)
        if (run/'STOP_AFTER_EPOCH').exists():
            (run/'STOP_AFTER_EPOCH').unlink();status('stopped',completed_epoch=epoch,best_val_noise_loss=best);return
        if stale>=3:break
    status('completed',completed_epoch=epoch,best_val_noise_loss=best)


if __name__=='__main__':main()
