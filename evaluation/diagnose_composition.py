"""Controlled seen/unseen requests and validation-only losses for composition repair."""
import json
import hashlib
from pathlib import Path
from collections import Counter
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig,CompositionalTransformer


def main():
    torch.set_num_threads(4)
    out=Path('runs/composition_diagnosis');out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise SystemExit('Diagnosis already exists')
    path=Path('checkpoints/model_expanded_large/best.pt')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    meta=checkpoint['conditions_metadata'];fields=meta['condition_fields'];names=meta['condition_names']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**checkpoint['config'])).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    manifest=json.loads(Path('dataset_snow_candidate/manifest.json').read_text())
    def group(e):return 'snow' if e['ground']=='snow' else 'campsite' if e['objects']=='campsite' else 'original'
    report=dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                train_counts=dict(Counter(group(e) for e in manifest if e['split']=='train')),
                val_metrics={},seed=731401,temperature=1,top_k=50,requests=[])
    byname={e['filename']:e for e in manifest}
    val=torch.load('checkpoints/tokens_expanded/val_tokens.pt',map_location='cpu',weights_only=True)
    for tag in ('original','campsite','snow'):
        ids=[i for i,f in enumerate(val['filenames']) if group(byname[f])==tag]
        ids=[ids[i*len(ids)//64] for i in range(64)]
        losses=[]
        with torch.inference_mode():
            for j in range(0,len(ids),8):
                batch=ids[j:j+8];x=val['tokens'][batch].to(device);c=val['conditions'][batch].to(device)
                with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    logits,_=model(x,c,compute_loss=False)
                losses.extend(F.cross_entropy(logits.float().transpose(1,2),x,reduction='none').mean(1).tolist())
        report['val_metrics'][tag]=dict(images=len(ids),cross_entropy=sum(losses)/len(losses))
    scenes=[('day','mountains','snow','frozen_lake','igloo_trees'),
            ('night','plains','snow','frozen_lake','igloo_trees'),
            ('night','mountains','snow','frozen_lake','igloo_trees'),
            ('day','mountains','snow','none','igloo'),
            ('night','plains','snow','none','igloo'),
            ('night','mountains','snow','none','igloo')]
    conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in scenes for _ in range(4)],device=device)
    torch.manual_seed(report['seed'])
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        tokens=model.generate(conditions,temperature=1,top_k=50)
    codec=load_tokenizer(Path(checkpoint['tokenizer']['checkpoint']),device)
    with torch.inference_mode():pixels=((codec.decode_from_indices(tokens.reshape(-1,32,32))+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
    for i,values in enumerate(scenes):
        labels=dict(zip(fields,values));counts=dict(Counter(e['split'] for e in manifest if all(e[f]==v for f,v in labels.items())))
        report['requests'].append(dict(features=labels,split_counts=counts))
        sheet=Image.new('RGB',(1040,286),'#202028');draw=ImageDraw.Draw(sheet)
        draw.text((5,5),' / '.join(values)+(' | RESERVED' if not counts.get('train') else ' | SEEN'),fill='white')
        for k in range(4):
            im=Image.fromarray(pixels[i*4+k]);im.save(out/f'scene_{i+1}_{k}.png')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(k*260,28))
        sheet.save(out/f'scene_{i+1}.png')
    report['limitation']='Small development diagnostic. Requested scenes have been inspected; not an independent final test.'
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='requests'},indent=2))


if __name__=='__main__':main()
