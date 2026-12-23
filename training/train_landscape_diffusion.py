"""Full-data landscape diffusion baseline; original split and held-outs preserved."""
import copy
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from transformer.landscape_diffusion import LandscapeDiffusion


class Landscapes(Dataset):
    def __init__(self,split,limit=None):
        root=Path('dataset_consistency_candidate');schema=json.loads((root/'schema.json').read_text())
        self.names=schema['condition_names'];self.fields=schema['condition_fields']
        # Exact original file order, retained without Transformer token caches.
        index=json.loads((root/'split_index.json').read_text())
        if hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()!=index['manifest_sha256']:
            raise ValueError('Dataset manifest differs from the preserved training splits')
        manifest={e['filename']:e for e in json.loads((root/'manifest.json').read_text())}
        filenames=index['splits'][split]
        split_rows=[manifest[name] for name in filenames]
        split_labels=torch.tensor([[self.names[f].index(e[f]) for f in self.fields] for e in split_rows])
        indices=list(range(len(filenames)))
        if limit:
            indices=[]
            for obj in range(len(self.names['objects'])):
                pool=(split_labels[:,4]==obj).nonzero().flatten().tolist()
                count=min(len(pool),limit//6+(obj<limit%6))
                indices.extend(pool[j*len(pool)//count] for j in range(count))
        self.rows=[split_rows[i] for i in indices]
        assert all(e['split']==split for e in self.rows)
        assert not any(e['ground']=='snow' and e['water']=='river' for e in self.rows)
        assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in self.rows)
        assert not any(any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules']) for e in self.rows)
        self.labels=torch.tensor([[self.names[f].index(e[f]) for f in self.fields] for e in self.rows])
        self.images=torch.empty((len(self.rows),3,64,64),dtype=torch.uint8)
        for i,e in enumerate(self.rows):
            with Image.open(root/e['path']) as im:self.images[i]=torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1)
            if (i+1)%4096==0:print(f'Loading {split} RGB {i+1}/{len(self.rows)}',flush=True)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return self.images[i],self.labels[i]


def save_preview(model,names,fields,path,device):
    specs=[('day','mountains','grass','river','none'),('night','plains','sand','river','none'),('day','mountains','snow','none','igloo'),('night','plains','grass','none','campsite')]
    conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in specs],device=device)
    with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):images=model.sample(conditions,seed=754301,sampling_steps=50,guidance=2.)
    board=Image.new('RGB',(1024,280),'#202128');d=ImageDraw.Draw(board)
    for i,image in enumerate(images):
        im=Image.fromarray(((image.float().permute(1,2,0).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8'))
        d.text((i*256+3,3),'/'.join(specs[i]),fill='white');board.paste(im.resize((256,256),Image.Resampling.NEAREST),(i*256,24))
    board.save(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=Path('runs/landscape_diffusion_new'))
    parser.add_argument('--checkpoint-dir',type=Path,default=Path('checkpoints/landscape_diffusion_new'))
    args=parser.parse_args()
    torch.set_num_threads(4);torch.manual_seed(754001)
    run=args.run_dir;run.mkdir(parents=True,exist_ok=False);out=args.checkpoint_dir;out.mkdir(parents=True,exist_ok=False)
    def state(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    state(status='loading_original_rgb')
    train=Landscapes('train');val=Landscapes('val',512)
    assert {e['matched_group'] for e in train.rows}.isdisjoint({e['matched_group'] for e in val.rows})
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=dict(width=48,steps=1000,condition_sizes=tuple(len(train.names[f]) for f in train.fields))
    model=LandscapeDiffusion(**config).to(device);ema=copy.deepcopy(model).eval()
    for p in ema.parameters():p.requires_grad_(False)
    counts=torch.bincount(train.labels[:,4],minlength=6)
    sampler=WeightedRandomSampler(1/counts[train.labels[:,4]].double(),len(train),replacement=True,generator=torch.Generator().manual_seed(754002))
    loader=DataLoader(train,batch_size=16,sampler=sampler,num_workers=0,pin_memory=device.type=='cuda')
    validation=DataLoader(val,batch_size=16,num_workers=0,pin_memory=device.type=='cuda')
    epochs=50;patience=8;lr=.0002;opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    protocol=dict(model='Whole-image conditional pixel-space U-Net diffusion',objective='cosine v-prediction MSE',seed=754001,config=config,train_images=len(train),validation_images=len(val),batch_size=16,max_epochs=epochs,min_epochs=15,patience=patience,lr=lr,condition_dropout=.1,ema_decay=.999,
        manifest_sha256=hashlib.sha256(Path('dataset_consistency_candidate/manifest.json').read_bytes()).hexdigest(),
        object_training_counts=counts.tolist(),sampling='Equal expected mass for each of six object labels, with replacement',
        note='From scratch, full RGB images, no tokenizer or insertion stage. Exact current Transformer training membership; fixed object-balanced 512-image familiar validation subset. Snow+river and snow+campsite excluded. Fixed noise/timesteps for validation. Early stopping/checkpoint selection use familiar denoising loss; held-out outputs only generated after training. Training budgets and objectives differ, so losses are not directly comparable. No guarantee diffusion wins.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'Device {device}; parameters={sum(p.numel() for p in model.parameters()):,}; train={len(train)}; val={len(val)}; batches/epoch={len(loader)}',flush=True)
    best=float('inf');bestepoch=0;stale=0;history=[];updates=0
    for epoch in range(1,epochs+1):
        start=time.perf_counter();state(status='training',epoch=epoch,max_epochs=epochs,batches=len(loader));model.train();total=0.;count=0
        for batch,(pixels,conditions) in enumerate(loader,1):
            clean=pixels.to(device,non_blocking=True).float()/127.5-1;conditions=conditions.to(device,non_blocking=True)
            t=torch.randint(model.steps,(len(clean),),device=device);noise=torch.randn_like(clean);noisy,target=model.corrupt(clean,t,noise)
            updates+=1;factor=min(1.,updates/500)*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/epochs)))
            for group in opt.param_groups:group['lr']=lr*factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                prediction=model(noisy,t,conditions,drop=torch.rand(len(clean),device=device)<.1);loss=(prediction.float()-target).square().mean()
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update()
            decay=min(.999,(1+updates)/(10+updates))
            with torch.no_grad():
                for average,current in zip(ema.parameters(),model.parameters()):average.lerp_(current,1-decay)
            total+=float(loss.detach())*len(clean);count+=len(clean)
            if batch%100==0:
                print(f'Epoch {epoch}/{epochs} | batch {batch}/{len(loader)} | v-loss {total/count:.5f}',flush=True)
                state(status='training',epoch=epoch,max_epochs=epochs,batch=batch,batches=len(loader),train_loss=total/count)
        rng=torch.Generator(device=device).manual_seed(754003);vs=0.;n=0
        with torch.inference_mode():
            for pixels,conditions in validation:
                clean=pixels.to(device).float()/127.5-1;conditions=conditions.to(device);t=torch.randint(model.steps,(len(clean),),device=device,generator=rng)
                noise=torch.randn(clean.shape,device=device,generator=rng);noisy,target=ema.corrupt(clean,t,noise)
                with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):prediction=ema(noisy,t,conditions)
                vs+=float((prediction.float()-target).square().mean())*len(clean);n+=len(clean)
        value=vs/n;improved=value<best-.00001
        if improved:best=value;bestepoch=epoch;stale=0
        else:stale+=1
        record=dict(epoch=epoch,train_v_loss=total/count,val_v_loss=value,seconds=time.perf_counter()-start);history.append(record)
        bundle=dict(model_type='landscape_diffusion_v1',config=config,model_state=ema.state_dict(),raw_model_state=model.state_dict(),optimizer_state=opt.state_dict(),scaler_state=scaler.state_dict(),epoch=epoch,updates=updates,conditions_metadata=dict(condition_fields=train.fields,condition_names=train.names),protocol=protocol,val_loss=value)
        torch.save(bundle,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        if improved:torch.save(bundle,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch}/{epochs} | train {total/count:.6f} | val {value:.6f} | {record["seconds"]:.1f}s | '+('new best' if improved else 'no improvement'),flush=True)
        if epoch==1 or epoch%5==0:save_preview(ema,train.names,train.fields,run/f'epoch_{epoch:03d}_preview.png',device)
        state(status='training',completed_epoch=epoch,epoch=epoch,max_epochs=epochs,best_epoch=bestepoch,best_val_loss=best)
        if (run/'STOP_AFTER_EPOCH').exists():state(status='stopped',completed_epoch=epoch,best_epoch=bestepoch);return
        if epoch>=15 and stale>=patience:print('Early stopping: validation plateau.',flush=True);break
    selected=torch.load(out/'best.pt',map_location=device,weights_only=True)
    ema.load_state_dict(selected['model_state'])
    save_preview(ema,train.names,train.fields,run/'best_preview.png',device)
    state(status='completed',completed_epoch=epoch,best_epoch=bestepoch,preview=str(run/'best_preview.png'))


if __name__=='__main__':main()
