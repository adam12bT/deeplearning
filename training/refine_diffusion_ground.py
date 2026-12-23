"""Separate warm-start experiment penalizing unnecessary editable-ground changes."""
import copy
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Subset
from transformer.diffusion_inserter import DiffusionInserter
from training.train_diffusion_inserter import RGBCampsitePairs,diffusion_loss


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent',default='checkpoints/diffusion_insertion_pilot/best.pt')
    parser.add_argument('--run-dir',default='runs/diffusion_ground_refinement')
    parser.add_argument('--out-dir',default='checkpoints/diffusion_ground_refinement')
    parser.add_argument('--foreground-weight',type=float,default=0.)
    parser.add_argument('--edge-weight',type=float,default=0.)
    parser.add_argument('--tent-weight',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=737301)
    args=parser.parse_args()
    if min(args.foreground_weight,args.edge_weight,args.tent_weight)<0:parser.error('Loss weights must be nonnegative')
    torch.set_num_threads(4);torch.manual_seed(args.seed)
    run=Path(args.run_dir);out=Path(args.out_dir)
    run.mkdir(exist_ok=False);out.mkdir(exist_ok=False)
    parent_path=Path(args.parent)
    parent=torch.load(parent_path,map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DiffusionInserter(**parent['config']).to(device);model.load_state_dict(parent['model_state'])
    ema=copy.deepcopy(model).eval();optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.001)
    train=RGBCampsitePairs('train',include_tent=args.tent_weight>0);val=RGBCampsitePairs('val',include_tent=args.tent_weight>0)
    ids=[i*len(val)//128 for i in range(128)]
    train_loader=DataLoader(train,batch_size=16,shuffle=True)
    val_loader=DataLoader(Subset(val,ids),batch_size=16)
    protocol=dict(parent=str(parent_path),parent_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        epochs=8,patience=3,lr=5e-5,batch_size=16,seed=args.seed,preservation_weight=.5,
        foreground_weight=args.foreground_weight,edge_weight=args.edge_weight,tent_weight=args.tent_weight,
        objective='Masked epsilon MSE + 0.5*(ground L1 + 2*boundary L1) + foreground_weight*object RGB L1 + edge_weight*object gradient L1 + tent_weight*(tent RGB L1 + tent gradient L1)',
        note='Auxiliary terms use target edit metadata only as loss weights, never as an input silhouette. Applied only when alpha_bar>=0.1 to avoid unstable high-noise x0 gradients. Same rectangular masks and sampling algorithm as parent. No RGB blending or target-aware sampling. Campsite-only familiar data; snow+campsite excluded.')
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    def status(stage,**extra):(run/'status.json').write_text(json.dumps(dict(status=stage,**extra),indent=2))
    def validate():
        generator=torch.Generator(device=device).manual_seed(737102);total=0.;count=0
        with torch.inference_mode():
            for batch in val_loader:
                loss=diffusion_loss(ema,batch,device,generator,preservation_weight=.5,
                    foreground_weight=args.foreground_weight,edge_weight=args.edge_weight,tent_weight=args.tent_weight)
                total+=float(loss)*len(batch[0]);count+=len(batch[0])
        return total/count
    best=validate();stale=0;history=[]
    print(f'Warm-start combined validation objective {best:.6f}',flush=True)
    def save(path,epoch,value):
        torch.save(dict(model_type='rgb_diffusion_inserter_v1',config=parent['config'],epoch=epoch,
            model_state=ema.state_dict(),raw_model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),
            protocol=protocol,val_objective=value),path)
    save(out/'best.pt',0,best)
    for epoch in range(1,9):
        status('running',epoch=epoch,max_epochs=8);model.train();total=0.;count=0
        for step,batch in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True)
            loss=diffusion_loss(model,batch,device,preservation_weight=.5,
                foreground_weight=args.foreground_weight,edge_weight=args.edge_weight,tent_weight=args.tent_weight)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            with torch.no_grad():
                for average,current in zip(ema.parameters(),model.parameters()):average.lerp_(current,.005)
            total+=float(loss.detach())*len(batch[0]);count+=len(batch[0])
            if step%100==0:print(f'  train {step}/{len(train_loader)} | combined loss {total/count:.6f}',flush=True)
        value=validate();improved=value<best
        if improved:best=value;stale=0
        else:stale+=1
        history.append(dict(epoch=epoch,train_loss=total/count,val_loss=value))
        save(out/'last.tmp',epoch,value);(out/'last.tmp').replace(out/'last.pt')
        if improved:save(out/'best.tmp',epoch,value);(out/'best.tmp').replace(out/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2))
        print(f'Epoch {epoch}/8 | val combined {value:.6f} | {"new best" if improved else "no improvement"}',flush=True)
        if (run/'STOP_AFTER_EPOCH').exists():
            (run/'STOP_AFTER_EPOCH').unlink();status('stopped',completed_epoch=epoch);return
        if stale>=3:break
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==protocol['parent_sha256']
    status('completed',completed_epoch=epoch,best_val_objective=best)


if __name__=='__main__':main()
