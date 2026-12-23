"""Bounded supervised insertion pilot from existing matched familiar pairs."""
import hashlib
import argparse
import json
from pathlib import Path
import time
import torch
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F
from transformer.object_inserter import ObjectInserter


def campsite_window(edit,jitter=0):
    coords=edit.nonzero();y0,x0=coords.amin(0).tolist();y1,x1=coords.amax(0).tolist()
    height=max(10,y1-y0+1);width=max(12,x1-x0+1)
    # The whole target fits, but its offset within the window varies.
    top_low=max(0,y1-height+1);top_high=min(y0,32-height)
    left_low=max(0,x1-width+1);left_high=min(x0,32-width)
    top=top_low+jitter%max(1,top_high-top_low+1)
    left=left_low+(jitter//7)%max(1,left_high-left_low+1)
    mask=torch.zeros_like(edit);mask[top:top+height,left:left+width]=True
    assert not (edit&~mask).any()
    return mask


class InsertionPairs(Dataset):
    def __init__(self,directory,split,mask_policy='bbox'):
        self.split=split;self.mask_policy=mask_policy
        identity=json.loads((directory/'tokenizer.json').read_text())
        root=Path(identity['dataset_root'])
        schema=json.loads((root/'schema.json').read_text())
        if schema.get('split_unit')!='matched_background_group':raise ValueError('Matched groups required')
        rows=json.loads((root/'manifest.json').read_text())
        if any(e['ground']=='snow' and e['objects']=='campsite' for e in rows):raise ValueError('Target combination leaked')
        if hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()!=identity['manifest_sha256']:
            raise ValueError('Dataset identity mismatch')
        manifest={e['filename']:e for e in rows}
        data=torch.load(directory/f'{split}_tokens.pt',map_location='cpu',weights_only=True)
        self.tokens=data['tokens'].reshape(-1,32,32);self.objects=data['conditions'][:,4]
        self.conditions=data['conditions']
        groups={}
        for i,name in enumerate(data['filenames']):
            e=manifest[name]
            if e['split']!=split:raise ValueError('Wrong pair split')
            if any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules']):
                raise ValueError('Reserved feature rule leaked')
            groups.setdefault(e['matched_group'],[]).append(i)
        none=schema['condition_names']['objects'].index('none')
        self.pairs=[]
        for ids in groups.values():
            if len(ids)!=4:raise ValueError('Incomplete group')
            entries=[manifest[data['filenames'][i]] for i in ids]
            if len({(e['background_seed'],e['sky'],e['landform'],e['ground'],e['water']) for e in entries})!=1:
                raise ValueError('Unmatched pair background')
            base=next(i for i in ids if int(self.objects[i])==none)
            for target in ids:
                if target!=base:self.pairs.append((base,target))

    def __len__(self):return len(self.pairs)

    def __getitem__(self,index):
        base,target=self.pairs[index];background=self.tokens[base];desired=self.tokens[target]
        edit=background!=desired
        coords=edit.nonzero()
        if len(coords)==0:raise ValueError('Empty insertion target')
        y0,x0=coords.amin(0).tolist();y1,x1=coords.amax(0).tolist()
        # A rectangle, not the target silhouette: no shape is supplied at inference.
        mask=torch.zeros_like(edit);mask[max(0,y0-1):min(32,y1+2),max(0,x0-1):min(32,x1+2)]=True
        if self.mask_policy=='campsite_window' and int(self.objects[target])==3:
            jitter=int(torch.randint(0,10000,()).item()) if self.split=='train' else index*127+17
            mask=campsite_window(edit,jitter)
        return background,desired,self.objects[target],mask,edit


def epoch(model,loader,device,optimizer=None):
    model.train(optimizer is not None);total=0.;count=0
    with torch.set_grad_enabled(optimizer is not None):
        for number,batch in enumerate(loader,1):
            bg,target,objects,mask,edit=[value.to(device) for value in batch]
            features,gate=model(bg,objects,mask)
            # Actual changed patches only: unchanged snow/grass never dominate token CE.
            token_loss=F.cross_entropy(model.token_head(features[edit]),target[edit])
            gate_loss=F.binary_cross_entropy_with_logits(gate[mask],edit[mask].float(),
                pos_weight=torch.tensor(3.,device=device))
            loss=token_loss+.5*gate_loss
            if optimizer:
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            total+=float(loss.detach())*len(bg);count+=len(bg)
            if number%100==0:print(f'  {"train" if optimizer else "val"} {number}/{len(loader)} | loss {total/count:.4f}',flush=True)
    return total/count


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',default='runs/object_insertion_pilot')
    parser.add_argument('--out-dir',default='checkpoints/object_insertion_pilot')
    parser.add_argument('--init-from')
    parser.add_argument('--tokens-dir',default='checkpoints/tokens_consistency_candidate')
    parser.add_argument('--mask-policy',choices=['bbox','campsite_window'],default='bbox')
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--lr',type=float,default=2e-4)
    args=parser.parse_args()
    if args.epochs<1 or args.lr<=0:parser.error('Positive epochs and learning rate required')
    torch.set_num_threads(4);torch.manual_seed(735701)
    run=Path(args.run_dir);out=Path(args.out_dir)
    run.mkdir(exist_ok=False);out.mkdir(exist_ok=False)
    directory=Path(args.tokens_dir)
    identity=json.loads((directory/'tokenizer.json').read_text())
    codec_path=Path(identity['checkpoint'])
    if hashlib.sha256(codec_path.read_bytes()).hexdigest()!=identity['checkpoint_sha256']:raise ValueError('Codec changed')
    codec=torch.load(codec_path,map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ObjectInserter(codec['codebook']).to(device)
    if args.init_from:
        parent=torch.load(args.init_from,map_location='cpu',weights_only=True)
        if parent['tokenizer']!=identity:raise ValueError('Warm-start tokenizer mismatch')
        model.load_state_dict(parent['model_state'])
    train=InsertionPairs(directory,'train',args.mask_policy);val=InsertionPairs(directory,'val',args.mask_policy)
    # Fixed validation subset spanning object IDs. It selects a pilot, not a final benchmark.
    ids=[]
    for obj in range(1,6):
        pool=[i for i,(_,target) in enumerate(val.pairs) if int(val.objects[target])==obj]
        ids.extend(pool[i*len(pool)//min(128,len(pool))] for i in range(min(128,len(pool))))
    train_loader=DataLoader(train,batch_size=16,shuffle=True,num_workers=0)
    val_loader=DataLoader(torch.utils.data.Subset(val,ids),batch_size=16,num_workers=0)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    history=[];best=float('inf');stale=0
    def status(stage,**extra):(run/'status.json').write_text(json.dumps(dict(status=stage,**extra),indent=2))
    print(f'Device {device}; separate inserter parameters {sum(p.numel() for p in model.parameters()):,}; pairs train={len(train)}, validation={len(ids)}',flush=True)
    object_names=json.loads((directory/'condition_names.json').read_text())['condition_names']['objects']
    object_counts={name:sum(int(train.objects[target])==i for _,target in train.pairs) for i,name in enumerate(object_names) if i}
    print(f'Training object coverage: {object_counts}',flush=True)
    (run/'protocol.json').write_text(json.dumps(dict(model='Full-background conditional U-Net token editor with learned edit gate',
        seed=735701,max_epochs=args.epochs,batch_size=16,lr=args.lr,patience=3,mask_policy=args.mask_policy,
        parent_checkpoint=args.init_from,parent_sha256=hashlib.sha256(Path(args.init_from).read_bytes()).hexdigest() if args.init_from else None,
        training_pairs=len(train),validation_pairs=len(ids),training_object_counts=object_counts,tokenizer=identity,
        note='No snow+campsite pair. No background-generator weights updated. Fixed mask at inference; training mask is a padded target-edit bounding rectangle, which can convey size/location. Transfer is not guaranteed.'),indent=2))
    if args.init_from:
        best=epoch(model,val_loader,device)
        torch.save(dict(model_type='object_inserter_v1',model_state=model.state_dict(),epoch=0,
                        tokenizer=identity,val_loss=best,mask_policy=args.mask_policy),out/'best.pt')
        print(f'Warm-start baseline {best:.4f}',flush=True)
    for step in range(1,args.epochs+1):
        status('running',epoch=step,max_epochs=args.epochs);start=time.perf_counter()
        training=epoch(model,train_loader,device,optimizer);validation=epoch(model,val_loader,device)
        improved=validation<best
        if improved:best=validation;stale=0
        else:stale+=1
        history.append(dict(epoch=step,train_loss=training,val_loss=validation,seconds=time.perf_counter()-start))
        bundle=dict(model_type='object_inserter_v1',model_state=model.state_dict(),epoch=step,
                    mask_policy=args.mask_policy,
                    tokenizer=identity,val_loss=validation,optimizer_state=optimizer.state_dict(),torch_rng_state=torch.get_rng_state())
        torch.save(bundle,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        if improved:torch.save(bundle,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {step}/{args.epochs} | train {training:.4f} | val {validation:.4f} | {"new best" if improved else "no improvement"}',flush=True)
        if (run/'STOP_AFTER_EPOCH').exists():
            (run/'STOP_AFTER_EPOCH').unlink();status('stopped',completed_epoch=step,best_val_loss=best);return
        if stale>=3:break
    status('completed',completed_epoch=step,best_val_loss=best)


if __name__=='__main__':main()
