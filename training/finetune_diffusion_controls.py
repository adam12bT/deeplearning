"""Independent-control and campsite-focused diffusion pilot, unseen snow held out."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from training.train_landscape_diffusion import Landscapes,save_preview
from transformer.landscape_diffusion import LandscapeDiffusion


class WithEdits(Dataset):
    def __init__(self,base):
        self.base=base
        self.edits=torch.zeros((len(base),64,64),dtype=torch.bool)
        empty={e['matched_group']:i for i,e in enumerate(base.rows) if e['objects']=='none'}
        root=Path('dataset_consistency_candidate')
        manifest=json.loads((root/'manifest.json').read_text())
        empty_rows={e['matched_group']:e for e in manifest if e['objects']=='none'}
        for i,e in enumerate(base.rows):
            if e['objects']!='campsite':continue
            group=e['matched_group']
            if group in empty:bg=base.images[empty[group]]
            else:
                row=empty_rows[group];assert row['split']==e['split']
                with Image.open(root/row['path']) as im:bg=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1)
            self.edits[i]=(base.images[i]!=bg).any(0)
            assert self.edits[i].any()
    def __len__(self):return len(self.base)
    def __getitem__(self,i):return self.base.images[i],self.base.labels[i],self.edits[i]


def campsite_detail(predicted,clean,noisy,time,alpha_bar,edit,eligible=None):
    bar=alpha_bar[time][:,None,None,None]
    x0=bar.sqrt()*noisy-(1-bar).sqrt()*predicted
    active=edit & (alpha_bar[time]>=.3)[:,None,None]
    if eligible is not None:active=active&eligible[:,None,None]
    per_pixel=(x0-clean).abs().mean(1)
    pixel=(per_pixel*active).sum()/active.sum().clamp_min(1)
    roi=F.max_pool2d(active[:,None].float(),3,1,1)>0
    edges=[]
    for axis in (2,3):
        reference=torch.diff(clean,dim=axis);pred=torch.diff(x0,dim=axis)
        pairs=(roi[:,:,1:,:]|roi[:,:,:-1,:]) if axis==2 else (roi[:,:,:,1:]|roi[:,:,:,:-1])
        weights=pairs.float()*(1+2*(reference.abs().amax(1,keepdim=True)>.05))
        edges.append(((pred-reference).abs()*weights).sum()/(3*weights.sum().clamp_min(1)))
    return pixel,sum(edges)/2


def main():
    torch.set_num_threads(4);torch.manual_seed(765001)
    run=Path('runs/diffusion_independent_controls');run.mkdir(exist_ok=False)
    out=Path('checkpoints/diffusion_independent_controls');out.mkdir(exist_ok=False)
    def state(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    state(status='loading_and_auditing')
    parent_path=Path('checkpoints/landscape_diffusion_v1/best.pt');identity=hashlib.sha256(parent_path.read_bytes()).hexdigest()
    parent=torch.load(parent_path,map_location='cpu',weights_only=True)
    train=WithEdits(Landscapes('train'));val=WithEdits(Landscapes('val',512))
    assert {e['matched_group'] for e in train.base.rows}.isdisjoint({e['matched_group'] for e in val.base.rows})
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in train.base.rows+val.base.rows)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=LandscapeDiffusion(**parent['config']).to(device);model.load_state_dict(parent['model_state']);ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    masses=torch.tensor([.12,.12,.12,.4,.12,.12],dtype=torch.double)
    counts=torch.bincount(train.base.labels[:,4],minlength=6)
    sampler=WeightedRandomSampler(masses[train.base.labels[:,4]]/counts[train.base.labels[:,4]],len(train),replacement=True,generator=torch.Generator().manual_seed(765002))
    loader=DataLoader(train,batch_size=16,sampler=sampler,pin_memory=device.type=='cuda',num_workers=0)
    validation=DataLoader(val,batch_size=16,pin_memory=device.type=='cuda',num_workers=0)
    probabilities=torch.tensor([.1,.15,.35,.15,.1],device=device)
    epochs=12;opt=torch.optim.AdamW(model.parameters(),lr=.00003,weight_decay=.001);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    protocol=dict(parent=str(parent_path),parent_sha256=identity,seed=765001,config=parent['config'],train_images=len(train),validation_images=len(val),max_epochs=epochs,min_epochs=3,patience=3,batch_size=16,lr=.00003,independent_dropout=probabilities.tolist(),joint_dropout=.1,object_sampling_masses=masses.tolist(),campsite_rgb_weight=.2,campsite_edge_weight=.1,
        note='Full-image v-prediction fine-tune of a separate copy. RGB/edge supervision restricted to original matched campsite changed pixels at moderate noise and when object control is visible. Masks used only to weight training/validation loss; not inference inputs. Entire training split retained, campsite oversampled with other-label replay. Independent field-null conditioning added; joint-null preserved for standard CFG. Snow+campsite, snow+river, and snow+volcano remain absent. Familiar validation uses fixed noise/timesteps with all labels visible, selects checkpoint/stop. Final unseen requests generated only after training; no reference images, layouts or insertion. Improvements are a hypothesis, not guaranteed.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    @torch.inference_mode()
    def evaluate(current):
        current.eval();rng=torch.Generator(device=device).manual_seed(765003);total=0.;n=0
        for pixels,conditions,edit in validation:
            clean=pixels.to(device).float()/127.5-1;conditions=conditions.to(device);edit=edit.to(device)
            t=torch.randint(current.steps,(len(clean),),device=device,generator=rng);noise=torch.randn(clean.shape,device=device,generator=rng);noisy,target=current.corrupt(clean,t,noise)
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):pred=current(noisy,t,conditions)
            rgb,edge=campsite_detail(pred.float(),clean,noisy,t,current.alpha_bar,edit)
            loss=(pred.float()-target).square().mean()+.2*rgb+.1*edge
            total+=float(loss)*len(clean);n+=len(clean)
        return total/n
    state(status='evaluating_parent');best=evaluate(ema);bestepoch=0;stale=0;history=[]
    def bundle(epoch):return dict(model_type='landscape_diffusion_v1',config=parent['config'],model_state=ema.state_dict(),raw_model_state=model.state_dict(),optimizer_state=opt.state_dict(),scaler_state=scaler.state_dict(),conditions_metadata=parent['conditions_metadata'],epoch=epoch,parent_epoch=parent['epoch'],protocol=protocol,val_loss=best)
    torch.save(bundle(0),out/'best.pt')
    (run/'baseline.json').write_text(json.dumps(dict(combined_familiar_validation=best),indent=2))
    print(f'Parent validation objective {best:.6f}; train={len(train)}, val={len(val)}; max_epochs={epochs}',flush=True)
    for epoch in range(1,epochs+1):
        began=time.perf_counter();model.train();total=0.;n=0;state(status='training',epoch=epoch,max_epochs=epochs,batches=len(loader))
        for batch,(pixels,conditions,edit) in enumerate(loader,1):
            clean=pixels.to(device,non_blocking=True).float()/127.5-1;conditions=conditions.to(device,non_blocking=True);edit=edit.to(device,non_blocking=True)
            t=torch.randint(model.steps,(len(clean),),device=device);noise=torch.randn_like(clean);noisy,target=model.corrupt(clean,t,noise)
            drop=(torch.rand((len(clean),5),device=device)<probabilities[None])|(torch.rand((len(clean),1),device=device)<.1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):pred=model(noisy,t,conditions,drop=drop)
            rgb,edge=campsite_detail(pred.float(),clean,noisy,t,model.alpha_bar,edit,eligible=~drop[:,4])
            loss=(pred.float()-target).square().mean()+.2*rgb+.1*edge
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update()
            with torch.no_grad():
                for average,current in zip(ema.parameters(),model.parameters()):average.lerp_(current,.005)
            total+=float(loss.detach())*len(clean);n+=len(clean)
            if batch%100==0:
                print(f'Epoch {epoch}/{epochs} | batch {batch}/{len(loader)} | combined loss {total/n:.6f}',flush=True)
                state(status='training',epoch=epoch,max_epochs=epochs,batch=batch,batches=len(loader),train_loss=total/n)
        value=evaluate(ema);improved=value<best-.00001
        if improved:best=value;bestepoch=epoch;stale=0
        else:stale+=1
        history.append(dict(epoch=epoch,train_loss=total/n,val_combined_loss=value,seconds=time.perf_counter()-began))
        saved=bundle(epoch);saved['val_loss']=value
        torch.save(saved,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        if improved:torch.save(saved,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2));print(f'Epoch {epoch}: val {value:.6f}; best epoch {bestepoch}; stale {stale}',flush=True)
        if epoch==1 or epoch%3==0:save_preview(ema,train.base.names,train.base.fields,run/f'epoch_{epoch:03d}_familiar.png',device)
        if (run/'STOP_AFTER_EPOCH').exists() or (epoch>=3 and stale>=3):break
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==identity
    state(status='generating_comparison',completed_epoch=epoch,best_epoch=bestepoch)
    with (run/'comparison.log').open('w') as log:subprocess.run([sys.executable,'-u','-m','evaluation.compare_diffusion_controls'],stdout=log,stderr=subprocess.STDOUT,check=True)
    state(status='completed',completed_epoch=epoch,best_epoch=bestepoch,gallery=str(run/'comparison/index.html'))


if __name__=='__main__':main()
