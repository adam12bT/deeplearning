"""Small campsite-only sequence pilot; no unseen background combinations trained."""
import hashlib
import json
from pathlib import Path
import time
import torch
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F
from training.train_object_inserter import InsertionPairs
from transformer.ar_object_inserter import ARObjectInserter


class CampsiteSequences(Dataset):
    def __init__(self,split):
        self.pairs=InsertionPairs(Path('checkpoints/tokens_consistency_candidate'),split,'campsite_window')
        self.ids=[i for i,(_,target) in enumerate(self.pairs.pairs) if int(self.pairs.objects[target])==3]

    def __len__(self):return len(self.ids)

    def __getitem__(self,index):
        bg,target,obj,mask,edit=self.pairs[self.ids[index]]
        positions=mask.flatten().nonzero().flatten()
        if len(positions)!=120:raise ValueError('Campsite exceeds pilot window')
        wanted=target.flatten()[positions]
        changed=edit.flatten()[positions]
        return bg,positions,obj,wanted,changed


def run_epoch(model,loader,device,optimizer=None):
    model.train(optimizer is not None);total=0.;count=0
    with torch.set_grad_enabled(optimizer is not None):
        for step,batch in enumerate(loader,1):
            bg,positions,obj,wanted,changed=[x.to(device) for x in batch]
            actions=torch.where(changed,wanted,model.copy_id)
            logits=model(bg,positions,obj,actions)
            losses=F.cross_entropy(logits.transpose(1,2),actions,reduction='none')
            weights=torch.where(changed,2.,1.)
            loss=((losses*weights).sum(1)/weights.sum(1)).mean()
            if optimizer:
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(bg);count+=len(bg)
            if step%50==0:print(f'  {"train" if optimizer else "val"} {step}/{len(loader)} | loss {total/count:.4f}',flush=True)
    return total/count


def main():
    torch.set_num_threads(4);torch.manual_seed(736101)
    run=Path('runs/ar_object_insertion_pilot');out=Path('checkpoints/ar_object_insertion_pilot')
    run.mkdir(exist_ok=False);out.mkdir(exist_ok=False)
    identity=json.loads(Path('checkpoints/tokens_consistency_candidate/tokenizer.json').read_text())
    codec_path=Path(identity['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    codec=torch.load(codec_path,map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=ARObjectInserter(codec['codebook']).to(device)
    train=CampsiteSequences('train');val=CampsiteSequences('val')
    train_loader=DataLoader(train,batch_size=32,shuffle=True)
    val_loader=DataLoader(val,batch_size=32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01)
    protocol=dict(model='Causal 2-layer region decoder with full-background cross attention and COPY action',
        width=128,layers=2,dropout=.1,seed=736101,train_pairs=len(train),val_pairs=len(val),
        max_epochs=8,batch_size=32,lr=2e-4,patience=3,tokenizer=identity,
        note='Campsite-only familiar pairs. Train mask offsets jitter; validation offsets fixed. Teacher forcing never exposes future object actions. No snow campsite, no generator updates. Initial pilot evaluates familiar scenes before any transfer claim.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'Device {device}; parameters {sum(p.numel() for p in model.parameters()):,}; campsite pairs {len(train)} train / {len(val)} validation',flush=True)
    best=float('inf');stale=0;history=[]
    def status(stage,**extra):(run/'status.json').write_text(json.dumps(dict(status=stage,**extra),indent=2))
    for epoch in range(1,9):
        status('running',epoch=epoch,max_epochs=8);start=time.perf_counter()
        training=run_epoch(model,train_loader,device,optimizer)
        validation=run_epoch(model,val_loader,device)
        improved=validation<best
        if improved:best=validation;stale=0
        else:stale+=1
        history.append(dict(epoch=epoch,train_loss=training,val_loss=validation,seconds=time.perf_counter()-start))
        checkpoint=dict(model_type='ar_object_inserter_v1',epoch=epoch,model_state=model.state_dict(),
            tokenizer=identity,config=dict(width=128,layers=2,dropout=.1),val_loss=validation,
            optimizer_state=optimizer.state_dict())
        torch.save(checkpoint,out/'last.tmp');(out/'last.tmp').replace(out/'last.pt')
        if improved:torch.save(checkpoint,out/'best.tmp');(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch}/8 | train {training:.4f} | val {validation:.4f} | {"new best" if improved else "no improvement"}',flush=True)
        if (run/'STOP_AFTER_EPOCH').exists():
            (run/'STOP_AFTER_EPOCH').unlink();status('stopped',completed_epoch=epoch,best_val_loss=best);return
        if stale>=3:break
    status('completed',completed_epoch=epoch,best_val_loss=best)


if __name__=='__main__':main()
