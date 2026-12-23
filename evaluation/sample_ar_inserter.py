"""Familiar-scene visual prerequisite for the autoregressive insertion pilot."""
import json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.ar_object_inserter import ARObjectInserter
from transformer.object_inserter import ObjectInserter
from training.train_ar_inserter import CampsiteSequences


def main():
    torch.set_num_threads(4)
    out=Path('runs/ar_object_insertion_pilot/familiar_sampling_comparison');out.mkdir(exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load('checkpoints/ar_object_insertion_pilot/best.pt',map_location='cpu',weights_only=True)
    model=ARObjectInserter(checkpoint['model_state']['codebook'],**checkpoint['config']).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    parent=torch.load('checkpoints/object_insertion_pilot/best.pt',map_location='cpu',weights_only=True)
    assert parent['tokenizer']==checkpoint['tokenizer']
    baseline=ObjectInserter(parent['model_state']['codebook']).to(device).eval()
    baseline.load_state_dict(parent['model_state'])
    codec=load_tokenizer(Path(checkpoint['tokenizer']['checkpoint']),device)
    val=CampsiteSequences('val')
    rows=[]
    for index in [i*len(val)//6 for i in range(6)]:
        bg,positions,obj,wanted,changed=val[index]
        mask=torch.zeros((1,1024),dtype=torch.bool,device=device).scatter_(1,positions[None].to(device),True).reshape(1,32,32)
        with torch.inference_mode():
            ar=model.insert(bg[None].to(device),positions[None].to(device),obj[None].to(device))[0].cpu()
            torch.manual_seed(736201+index)
            sampled=model.insert(bg[None].to(device),positions[None].to(device),obj[None].to(device),temperature=.8,top_k=20)[0].cpu()
            old,_=baseline.insert(bg[None].to(device),obj[None].to(device),mask)
        target=bg.clone().flatten();target[positions]=wanted;target=target.reshape(32,32)
        assert torch.equal(ar.flatten()[~mask.cpu().flatten()],bg.flatten()[~mask.cpu().flatten()])
        rows.append((index,bg,target,old[0].cpu(),ar,sampled))
        print(f'Generated familiar validation example {index}',flush=True)
    board=Image.new('RGB',(1340,len(rows)*286+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((5,8),'FAMILIAR VALIDATION | background / reference / old editor / AR greedy / AR sampled (T=.8, top-k=20)',fill='white')
    report=dict(epoch=checkpoint['epoch'],examples=[],note='Target-derived bounding rectangles supply approximate placement. No future target actions are supplied during generation. These are familiar-scene prerequisites, not unseen-combination results.')
    for row,(index,bg,target,old,ar,sampled) in enumerate(rows):
        for col,(tag,tokens) in enumerate((('background',bg),('reference',target),('old_editor',old),('ar_greedy',ar),('ar_sampled',sampled))):
            with torch.inference_mode():pixels=((codec.decode_from_indices(tokens[None].to(device))+1)*127.5).clamp(0,255).round().byte()[0].permute(1,2,0).cpu().numpy()
            im=Image.fromarray(pixels);im.save(out/f'{row+1:02d}_{tag}.png')
            x,y=col*268,36+row*286;draw.text((x+3,y+3),f'validation {index} | {tag}',fill='white')
            board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
        report['examples'].append(dict(validation_index=index,ar_changed_tokens=int((ar!=bg).sum()),sampled_changed_tokens=int((sampled!=bg).sum()),sampling_seed=736201+index,temperature=.8,top_k=20))
    board.save(out/'comparison.png');(out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Autoregressive insertion: familiar checks</h1><p>Same background and placement region for both editors. Reference uses real validation target tokens; model output is generated from scratch without those target actions. Inspect tent completeness, separate flames, duplicates and boundaries.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery ready: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
