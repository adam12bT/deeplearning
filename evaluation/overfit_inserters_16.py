"""Deliberate memorization diagnostic for both object insertion architectures."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from training.train_ar_inserter import CampsiteSequences
from transformer.ar_object_inserter import ARObjectInserter
from transformer.object_inserter import ObjectInserter
from tokenizer.checkpoints import load_tokenizer


def fixed_batch(split,device):
    dataset=CampsiteSequences(split)
    ids=[i*len(dataset)//16 for i in range(16)]
    examples=[dataset[i] for i in ids] # Freeze all masks once; no further jitter.
    tensors=[torch.stack([e[j] for e in examples]).to(device) for j in range(5)]
    bg,positions,obj,wanted,changed=tensors
    mask=torch.zeros((16,1024),dtype=torch.bool,device=device).scatter_(1,positions,True).reshape_as(bg)
    target=bg.flatten(1).clone().scatter_(1,positions,wanted).reshape_as(bg)
    return dict(background=bg,positions=positions,objects=obj,wanted=wanted,changed=changed,mask=mask,target=target,indices=ids)


@torch.inference_mode()
def assess(model,kind,batch):
    model.eval();bg=batch['background'];target=batch['target'];mask=batch['mask']
    if kind=='autoregressive':
        pred=model.insert(bg,batch['positions'],batch['objects'])
        actions=torch.where(batch['changed'],batch['wanted'],model.copy_id)
        teacher=model(bg,batch['positions'],batch['objects'],actions).argmax(-1)
        teacher_accuracy=float((teacher==actions).float().mean())
    else:
        pred,_=model.insert(bg,batch['objects'],mask);teacher_accuracy=None
    same=pred==target;changed=bg!=target
    assert torch.equal(pred[~mask],bg[~mask])
    metrics=dict(exact_images=int(same.flatten(1).all(1).sum()),total_images=len(bg),
                 region_token_accuracy=float(same[mask].float().mean()),
                 target_changed_token_accuracy=float(same[changed].float().mean()),
                 teacher_forced_action_accuracy=teacher_accuracy,
                 outside_mask_unchanged=True)
    return pred,metrics


def main():
    torch.set_num_threads(4);torch.manual_seed(736501)
    out=Path('runs/inserter_overfit16');out.mkdir(exist_ok=False)
    checkpoint_dir=Path('checkpoints/inserter_overfit16');checkpoint_dir.mkdir(exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=fixed_batch('train',device);heldout=fixed_batch('val',device)
    # Diagnostic fits train examples only. Validation images never enter updates.
    torch.save({tag:{k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
                for tag,batch in [('train',train),('validation',heldout)]},out/'fixed_examples.pt')
    parents=dict(feedforward=Path('checkpoints/object_insertion_pilot/best.pt'),
                 autoregressive=Path('checkpoints/ar_object_insertion_pilot/best.pt'))
    report=dict(seed=736501,steps_max=1500,lr=.0003,examples=16,models={},
        note='Intentional fit of sixteen fixed familiar training examples, not a generalization benchmark. Separate untouched validation examples are measured only before and after fitting. Exact means all 1024 output token IDs match the tokenized target. Success does not prove unseen combination ability or rule out every implementation issue.')
    outputs={};identity=None
    def status(**values):(out/'status.json').write_text(json.dumps(values,indent=2))
    for kind,path in parents.items():
        parent=torch.load(path,map_location='cpu',weights_only=True);identity=parent['tokenizer']
        model=(ARObjectInserter(parent['model_state']['codebook'],**parent['config']) if kind=='autoregressive'
               else ObjectInserter(parent['model_state']['codebook'])).to(device)
        model.load_state_dict(parent['model_state'])
        initial_train,before=assess(model,kind,train);initial_val,before_val=assess(model,kind,heldout)
        print(f'{kind}: before fitting {before}',flush=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.)
        history=[];after=before;pred=initial_train
        for step in range(1,1501):
            model.train();bg=train['background'];mask=train['mask'];target=train['target']
            if kind=='autoregressive':
                actions=torch.where(train['changed'],train['wanted'],model.copy_id)
                logits=model(bg,train['positions'],train['objects'],actions)
                weights=torch.where(train['changed'],2.,1.)
                losses=F.cross_entropy(logits.transpose(1,2),actions,reduction='none')
                loss=((losses*weights).sum(1)/weights.sum(1)).mean()
            else:
                features,gate=model(bg,train['objects'],mask)
                edits=bg!=target
                loss=F.cross_entropy(model.token_head(features[edits]),target[edits])+.5*F.binary_cross_entropy_with_logits(
                    gate[mask],edits[mask].float(),pos_weight=torch.tensor(3.,device=device))
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            if step%100==0:
                status(status='running',model=kind,step=step,max_steps=1500)
                print(f'{kind} step {step}/1500 | loss {float(loss.detach()):.6f}',flush=True)
            if step%250==0 or step==1500:
                pred,after=assess(model,kind,train)
                history.append(dict(step=step,loss=float(loss.detach()),**after))
                print(f'{kind} free-running train check: {after}',flush=True)
                if after['exact_images']==16:break
            if (out/'STOP_AFTER_CHECK').exists():
                status(status='stopped',model=kind,step=step);return
        after_val,metrics_val=assess(model,kind,heldout)
        outputs[kind]=(initial_train.cpu(),pred.cpu(),initial_val.cpu(),after_val.cpu())
        report['models'][kind]=dict(parent=str(path),parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            training_steps=step,training_before=before,training_after=after,
            validation_before=before_val,validation_after=metrics_val,history=history)
        torch.save(dict(model_type=kind+'_overfit16_diagnostic',model_state=model.state_dict(),
                        tokenizer=identity,steps=step),checkpoint_dir/f'{kind}.pt')
        (out/'report.json').write_text(json.dumps(report,indent=2))
    codec_path=Path(identity['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    codec=load_tokenizer(codec_path,device)
    for split,batch,offset in [('training',train,0),('validation',heldout,2)]:
        columns=[('background',batch['background'].cpu()),('reference',batch['target'].cpu()),
                 ('old_before',outputs['feedforward'][offset]),('old_fitted16',outputs['feedforward'][offset+1]),
                 ('AR_before',outputs['autoregressive'][offset]),('AR_fitted16',outputs['autoregressive'][offset+1])]
        board=Image.new('RGB',(1176,16*220+34),'#202028');draw=ImageDraw.Draw(board)
        draw.text((4,8),split.upper()+' | deliberately fit 16 training examples; validation never used in updates',fill='white')
        for col,(name,tokens) in enumerate(columns):
            with torch.inference_mode():pixels=((codec.decode_from_indices(tokens.to(device))+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
            for row,p in enumerate(pixels):
                im=Image.fromarray(p);im.save(out/f'{split}_{row+1:02d}_{name}.png')
                x,y=col*196,34+row*220;draw.text((x+3,y+3),f'#{row+1} {name}',fill='white')
                board.paste(im.resize((192,192),Image.Resampling.NEAREST),(x,y+24))
        board.save(out/f'{split}_comparison.png')
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>16-example overfit diagnostic</h1><p>Deliberate memorization test. First board: fitted training examples. Second: separate familiar validation examples, never used in updates. Columns compare both models before/after fitting.</p><h2>Training 16</h2><img style="max-width:100%;image-rendering:pixelated" src="training_comparison.png"><h2>Validation 16</h2><img style="max-width:100%;image-rendering:pixelated" src="validation_comparison.png"></body></html>')
    status(status='completed',models=list(report['models']))
    print(f'Completed: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
