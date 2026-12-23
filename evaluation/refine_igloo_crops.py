"""Igloo-prioritized fine-tuning, snow-only igloos and replay of all other kinds."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from evaluation.fit_object_crops import collect,CropRGBA,KINDS,assess


def main():
    torch.set_num_threads(4);torch.manual_seed(744001)
    run=Path('runs/igloo_crop_refinement');run.mkdir(exist_ok=False)
    out=Path('checkpoints/igloo_crop_refinement');out.mkdir(exist_ok=False)
    parent=Path('checkpoints/object_crops_rgba/best.pt');identity=hashlib.sha256(parent.read_bytes()).hexdigest()
    def state(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    state(status='loading_more_snow_igloos')
    train,tm=collect('train',dict(igloo=64,igloo_trees=64));val,vm=collect('val')
    assert {m['matched_group'] for m in tm}.isdisjoint({m['matched_group'] for m in vm})
    assert all(m['ground']=='snow' for m in tm if m['kind']=='igloo')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=[v.to(device) for v in train];val=[v.to(device) for v in val]
    model=CropRGBA().to(device);model.load_state_dict(torch.load(parent,map_location=device,weights_only=True)['model_state'])
    with torch.inference_mode():before,bmae,biou=assess(model,val)
    igloo=torch.tensor([i for i,m in enumerate(tm) if m['kind']=='igloo'],device=device)
    other=torch.tensor([i for i,m in enumerate(tm) if m['kind']!='igloo'],device=device)
    vi=[i for i,m in enumerate(vm) if m['kind']=='igloo']
    def score(mae,iou):return float(mae[vi].mean()+10*(1-iou[vi].mean()))
    best=score(bmae,biou);best_step=0;stale=0;history=[]
    torch.save(dict(model_state=model.state_dict(),kinds=KINDS,step=0,parent_sha256=identity),out/'best.pt')
    opt=torch.optim.Adam(model.parameters(),lr=.00015)
    for step in range(1,1601):
        ids=torch.cat((igloo[torch.randint(len(igloo),(20,),device=device)],other[torch.randint(len(other),(20,),device=device)]))
        bg,crop,target,edit,valid,sky,kind,size=[v[ids] for v in train]
        rgb,logits=model(bg,crop,sky,kind,size);alpha=logits.sigmoid();comp=rgb*alpha+crop*(1-alpha)
        weights=torch.where(kind==KINDS.index('igloo'),2.,1.)[:,None,None,None]
        fg=((rgb-target).abs()*edit*weights).sum()/(3*(edit*weights).sum())
        gate=(F.binary_cross_entropy_with_logits(logits,edit,reduction='none')*valid*weights).sum()/(valid*weights).sum()
        pixel=((comp-target).abs()*valid*weights).sum()/(3*(valid*weights).sum())
        edge=sum((torch.diff(comp,dim=d)-torch.diff(target,dim=d)).abs().mean() for d in (2,3))
        loss=fg+gate+pixel+.5*edge;opt.zero_grad();loss.backward();opt.step()
        if step%100==0:print(f'Step {step}/1600 | combined loss {loss.item():.5f}',flush=True);state(status='training',step=step,max_steps=1600,best_step=best_step)
        if step%200==0:
            _,mae,iou=assess(model,val);value=score(mae,iou)
            history.append(dict(step=step,igloo_mae_255=float(mae[vi].mean()),igloo_alpha_iou=float(iou[vi].mean())))
            print('Validation:',history[-1],flush=True)
            if value<best-.001:
                best=value;best_step=step;stale=0
                torch.save(dict(model_state=model.state_dict(),kinds=KINDS,step=step,parent_sha256=identity),out/'best.pt')
            else:stale+=1
            if stale>=3:print('Stopping: three validation checks without improvement.',flush=True);break
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model_state'])
    after,amae,aiou=assess(model,val)
    results={}
    for kind in KINDS:
        ids=[i for i,m in enumerate(vm) if m['kind']==kind]
        results[kind]=dict(before_mae_255=float(bmae[ids].mean()),after_mae_255=float(amae[ids].mean()),before_iou=float(biou[ids].mean()),after_iou=float(aiou[ids].mean()))
    board=Image.new('RGB',(768,len(vi)*215),'#202128');draw=ImageDraw.Draw(board)
    for row,i in enumerate(vi):
        draw.text((3,row*215+3),f'{vm[i]["sky"]} / snow | original target / before / after',fill='white')
        for col,t in enumerate((val[2][i],before[i],after[i])):
            im=Image.fromarray(((t.detach().cpu().permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
            board.paste(im.resize((256,192),Image.Resampling.NEAREST),(col*256,row*215+23))
    board.save(run/'comparison.png')
    report=dict(parent=str(parent),parent_sha256=identity,best_step=best_step,completed_step=step,history=history,results=results,training_examples=tm,validation_examples=vm,protocol='128 snow-only training igloo instances from 64 igloo and 64 igloo+trees scenes, plus replay of other kinds. Half every batch is igloo. Extra RGB/edge supervision. Validation selects checkpoint and early stopping; sand/rock transfer not used for selection. Explicit reference position/size; no autonomous placement or unseen-target training.')
    (run/'report.json').write_text(json.dumps(report,indent=2))
    (run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Igloo refinement</h1><p>Original target | before | after, all 32 fixed snow validation instances. Sand/rock results are a separate transfer test.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==identity
    state(status='completed',best_step=best_step,step=step);print(json.dumps(results),flush=True)


if __name__=='__main__':main()
