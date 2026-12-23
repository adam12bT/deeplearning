"""Deliberate 16-RGB-example fit; contrast denoising estimates with full sampling."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from datasets.build_campsite_candidate import render_campsite
from training.train_diffusion_inserter import RGBCampsitePairs,diffusion_loss
from transformer.diffusion_inserter import DiffusionInserter


def fixed_examples(split,device):
    data=RGBCampsitePairs(split);ids=[i*len(data)//16 for i in range(16)]
    values=[data[i] for i in ids]
    batch=[torch.stack([v[k] for v in values]).to(device) for k in range(5)]
    tents=[];metadata=[]
    for i in ids:
        e=data.entries[i];labels={f:e[f] for f in ('sky','landform','ground','water','objects')}
        rendered=render_campsite(labels,e['background_seed'])
        assert np.array_equal(np.asarray(rendered),data.targets[i].permute(1,2,0).numpy())
        x,y=rendered.info['campsite_position'];tent=Image.new('L',(64,64))
        ImageDraw.Draw(tent).polygon([(x+1,y-5),(x+6,y-12),(x+12,y-5)],fill=1)
        tents.append(torch.from_numpy(np.asarray(tent).copy()).bool())
        metadata.append(dict(filename=e['filename'],matched_group=e['matched_group'],split=split,
                             sky=e['sky'],ground=e['ground'],validation_or_train_index=i))
    return (*batch,torch.stack(tents).to(device)),metadata


@torch.inference_mode()
def sampling_check(model,batch,seeds):
    bg,target,mask,edit,obj=batch[:5];model.eval()
    results=[];metrics=[]
    def error(prediction,region):
        values=(prediction-target).abs().mean(1)*127.5
        return ((values*region).sum((1,2))/region.sum((1,2)).clamp_min(1)).tolist()
    for seed in seeds:
        pred=model.sample(bg,mask,obj,seed);results.append(pred.cpu())
        metrics.append(dict(seed=seed,object_mae_255=error(pred,edit),
            unchanged_ground_mae_255=error(pred,mask&~edit),
            outside_mask_unchanged=torch.equal(pred.masked_select(~mask[:,None]),bg.masked_select(~mask[:,None]))))
    return results,metrics


@torch.inference_mode()
def one_step_estimates(model,batch):
    bg,target,mask,_,obj=batch[:5];model.eval();result={}
    for t in (10,50,99):
        generator=torch.Generator(device=bg.device).manual_seed(738101+t)
        noise=torch.randn(target.shape,device=bg.device,generator=generator)
        time=torch.full((len(bg),),t,device=bg.device,dtype=torch.long)
        noisy=model.corrupt(target,bg,mask,time,noise)
        epsilon=model(noisy,bg,mask,obj,time);bar=model.alpha_bar[t]
        x0=((noisy-(1-bar).sqrt()*epsilon)/bar.sqrt()).clamp(-1,1)
        result[t]=torch.where(mask[:,None],x0,bg).cpu()
    return result


def main():
    torch.set_num_threads(4);torch.manual_seed(738001)
    out=Path('runs/diffusion_overfit16');out.mkdir(exist_ok=False)
    checkpoint_dir=Path('checkpoints/diffusion_overfit16');checkpoint_dir.mkdir(exist_ok=False)
    parent_path=Path('checkpoints/diffusion_tent_refinement/best.pt')
    parent_hash=hashlib.sha256(parent_path.read_bytes()).hexdigest()
    parent=torch.load(parent_path,map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DiffusionInserter(**parent['config']).to(device);model.load_state_dict(parent['model_state'])
    train,train_meta=fixed_examples('train',device);val,val_meta=fixed_examples('val',device)
    assert {e['matched_group'] for e in train_meta}.isdisjoint(e['matched_group'] for e in val_meta)
    seeds=[738201,738202]
    before,before_metrics=sampling_check(model,train,seeds)
    before_x0=one_step_estimates(model,train)
    val_before,val_before_metrics=sampling_check(model,val,seeds[:1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.)
    report=dict(parent=str(parent_path),parent_sha256=parent_hash,max_steps=2000,lr=1e-4,seed=738001,
        training_examples=train_meta,validation_examples=val_meta,sampling_seeds=seeds,
        before=before_metrics,validation_before=val_before_metrics,history=[],
        note='Intentional memorization diagnostic: fit only sixteen fixed original RGB training examples, with fresh diffusion noise/timesteps per update. No EMA during this diagnostic. No tokenizer or palette projection. One-step estimates receive noisy TRUE targets and are not free generation. Near-pure-noise one-step x0 is ill-conditioned; its failure alone is not a sampler bug. Different valid object placement affects pixel errors. Validation never used in updates or early-stop decisions.')
    def state(**values):(out/'status.json').write_text(json.dumps(values,indent=2))
    print('Before fit mean object errors:',[float(np.mean(m['object_mae_255'])) for m in before_metrics],flush=True)
    after=before;after_metrics=before_metrics
    for step in range(1,2001):
        model.train();optimizer.zero_grad(set_to_none=True)
        loss=diffusion_loss(model,train,device,preservation_weight=.5,foreground_weight=.5,edge_weight=.5,tent_weight=.75)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step%100==0:
            state(status='running',step=step,max_steps=2000)
            print(f'Step {step}/2000 | combined loss {float(loss.detach()):.6f}',flush=True)
        if step%500==0:
            after,after_metrics=sampling_check(model,train,seeds)
            record=dict(step=step,training_loss=float(loss.detach()),sampling=after_metrics)
            report['history'].append(record)
            (out/'report.json').write_text(json.dumps(report,indent=2))
            print('Free-running mean object errors:',[float(np.mean(m['object_mae_255'])) for m in after_metrics],flush=True)
            # Strong per-example criterion rather than a mean hiding failures.
            if all(max(m['object_mae_255'])<1.5 and max(m['unchanged_ground_mae_255'])<1.5 for m in after_metrics):
                print('All fixed training examples below 1.5/255 object and ground MAE for both seeds',flush=True);break
        if (out/'STOP_AFTER_CHECK').exists():
            state(status='stopped',step=step);return
    after_x0=one_step_estimates(model,train)
    val_after,val_after_metrics=sampling_check(model,val,seeds[:1])
    report.update(steps_completed=step,after=after_metrics,validation_after=val_after_metrics)
    def estimate_errors(pictures):
        result={}
        target=train[1].cpu();region=train[3].cpu()
        for t,pred in pictures.items():
            error=(pred-target).abs().mean(1)*127.5
            result[str(t)]=((error*region).sum((1,2))/region.sum((1,2)).clamp_min(1)).tolist()
        return result
    report['noisy_target_one_step_object_mae_255']=dict(before=estimate_errors(before_x0),after=estimate_errors(after_x0))
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==parent_hash
    torch.save(dict(model_type='rgb_diffusion_overfit16_diagnostic',config=parent['config'],model_state=model.state_dict(),
        steps=step,parent_sha256=parent_hash),checkpoint_dir/'model.pt')
    torch.save(dict(training=[t.cpu() for t in train],validation=[t.cpu() for t in val]),out/'fixed_examples.pt')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    html=['<html><head><style>body{background:#202028;color:white;font:16px sans-serif}article{border:1px solid #555;padding:10px;margin:16px 0}.strip{display:flex;flex-wrap:wrap;gap:10px}figure{margin:0}img{image-rendering:pixelated;width:180px}figcaption{max-width:180px}</style></head><body><h1>Diffusion: sixteen-example diagnostic</h1><p>Original RGB, no tokenizer. Fixed training examples are intentionally fitted. Validation examples are excluded from updates. Full samples start from pure noise. One-step estimates below are separate diagnostics that receive the noisy real target.</p>']
    def image_file(name,tensor,box):
        array=((tensor+1)*127.5).clamp(0,255).round().byte().permute(1,2,0).numpy()
        Image.fromarray(array).crop(box).save(out/name)
    for split,batch,metadata,pred_before,pred_after in [('training',train,train_meta,before,after),('validation',val,val_meta,val_before,val_after)]:
        html.append(f'<h2>{split}</h2>')
        for i,e in enumerate(metadata):
            coords=batch[2][i].nonzero();y0,x0=coords.amin(0).tolist();y1,x1=coords.amax(0).tolist();box=(x0,y0,x1+1,y1+1)
            html.append(f'<article><h3>{split} #{i+1}: {e["sky"]}/{e["ground"]}</h3><div class="strip">')
            items=[('reference',batch[1][i].cpu()),('before_seed1',pred_before[0][i]),('after_seed1',pred_after[0][i])]
            if split=='training':items += [('before_seed2',pred_before[1][i]),('after_seed2',pred_after[1][i])]
            for tag,tensor in items:
                name=f'{split}_{i+1:02d}_{tag}.png';image_file(name,tensor,box)
                html.append(f'<figure><img src="{name}"><figcaption>{tag}</figcaption></figure>')
            html.append('</div>')
            if split=='training':
                html.append('<details><summary>One-step clean estimates — receives the noisy true target, NOT free generation</summary><div class="strip">')
                for t in (10,50,99):
                    for tag,pictures in [('before',before_x0),('after',after_x0)]:
                        name=f'train_{i+1:02d}_x0_t{t}_{tag}.png';image_file(name,pictures[t][i],box)
                        html.append(f'<figure><img src="{name}"><figcaption>{tag}: noisy-target estimate t={t}</figcaption></figure>')
                html.append('</div></details>')
            html.append('</article>')
    (out/'index.html').write_text('\n'.join(html)+'</body></html>')
    state(status='completed',steps=step)
    print(f'Completed: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
