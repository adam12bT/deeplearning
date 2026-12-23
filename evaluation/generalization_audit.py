"""Direct AR generation audit: training exposure, nearest neighbours, diversity, review."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4);seed=749001;torch.manual_seed(seed)
    out=Path('runs/generalization_audit_v1');out.mkdir(exist_ok=False)
    def state(**kw):(out/'status.json').write_text(json.dumps(kw,indent=2))
    path=Path('checkpoints/model_condition_consistency/best.pt');p=torch.load(path,map_location='cpu',weights_only=True)
    fields=p['conditions_metadata']['condition_fields'];names=p['conditions_metadata']['condition_names']
    specs=[('familiar_sand_trees',('day','mountains','sand','none','trees')),
           ('familiar_snow_igloo',('day','mountains','snow','none','igloo')),
           ('reserved_night_volcano_sand',('night','volcano','sand','none','trees')),
           ('unseen_snow_campsite',('night','plains','snow','none','campsite')),
           ('unseen_sand_igloo',('day','plains','sand','none','igloo'))]
    rows=[dict(group=group,features=dict(zip(fields,values)),repeat=j) for group,values in specs for j in range(3)]
    exposure={};manifest_rows=[]
    for manifest in Path('.').glob('dataset*/manifest.json'):
        records=json.loads(manifest.read_text())
        if not isinstance(records,list):continue
        exposure[str(manifest)]={group:sum(e.get('split')=='train' and all(e.get(f)==v for f,v in zip(fields,values)) for e in records) for group,values in specs}
        if manifest.parent.name=='dataset_consistency_candidate':manifest_rows=records
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**p['config'])).to(device).eval();model.load_state_dict(p['model_state'])
    codec=load_tokenizer(Path(p['tokenizer']['checkpoint']),device)
    conditions=torch.tensor([[names[f].index(r['features'][f]) for f in fields] for r in rows],device=device)
    tokens=torch.empty((len(rows),0),dtype=torch.long,device=device)
    state(status='generating',samples=len(rows))
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        for step in range(1024):
            logits=model.lm_head(model._hidden(tokens,conditions)[:,-1]);cutoff=torch.topk(logits,50).values[:,-1:]
            logits=logits.masked_fill(logits<cutoff,-float('inf'))
            tokens=torch.cat((tokens,torch.multinomial(F.softmax(logits,dim=-1),1)),1)
            if (step+1)%256==0:print(f'Generating {step+1}/1024 tokens for 15 samples',flush=True);state(status='generating',token=step+1)
    with torch.inference_mode():images=((codec.decode_from_indices(tokens.reshape(-1,32,32))+1)/2).float().clamp(0,1)
    del model
    training=torch.load(Path(p['tokens_dir'])/'train_tokens.pt',map_location='cpu',weights_only=True)
    state(status='nearest_neighbour_search',training_images=len(training['tokens']))
    generated=images.flatten(1);gnorm=generated.square().sum(1)
    best=torch.full((len(rows),),float('inf'),device=device);nearest=torch.zeros(len(rows),dtype=torch.long,device=device)
    exact=torch.zeros(len(rows),dtype=torch.bool,device=device)
    with torch.inference_mode():
        for start in range(0,len(training['tokens']),128):
            source=training['tokens'][start:start+128].to(device)
            decoded=((codec.decode_from_indices(source.reshape(-1,32,32))+1)/2).float().clamp(0,1).flatten(1)
            dist=(gnorm[:,None]+decoded.square().sum(1)[None]-2*generated@decoded.T).clamp_min(0)/generated.shape[1]
            value,index=dist.min(1);improved=value<best;nearest=torch.where(improved,index+start,nearest);best=torch.minimum(best,value)
            exact|=(tokens[:,None]==source[None]).all(2).any(1)
    diversity={}
    for g,_ in specs:
        ids=[i for i,r in enumerate(rows) if r['group']==g]
        diversity[g]=dict(unique_token_grids=len(torch.unique(tokens[ids],dim=0)),samples=len(ids),
            mean_pairwise_rgb_mse=float(torch.stack([(images[a]-images[b]).square().mean() for a,b in itertools.combinations(ids,2)]).mean()))
    filenames={e['filename']:e for e in manifest_rows}
    sheet=Image.new('RGB',(768,len(rows)*285),'#202128');draw=ImageDraw.Draw(sheet)
    def image(t):return Image.fromarray((t.permute(1,2,0).cpu().numpy()*255).round().astype('uint8'))
    for i,row in enumerate(rows):
        nn_id=int(nearest[i]);filename=training['filenames'][nn_id]
        entry=filenames.get(filename) or filenames.get(Path(filename).name)
        if entry is None:raise ValueError('Nearest source provenance missing')
        with Image.open(Path('dataset_consistency_candidate')/entry['path']) as im:original=im.convert('RGB').copy()
        generated_im=image(images[i]);generated_im.save(out/f'{i+1:02d}_generated.png');original.save(out/f'{i+1:02d}_nearest.png')
        with torch.inference_mode():reconstruction=image(((codec.decode_from_indices(training['tokens'][nn_id:nn_id+1].to(device).reshape(1,32,32))+1)/2).clamp(0,1)[0])
        draw.text((4,i*285+3),f'{i+1}: {row["group"]} | RGB MSE to nearest {best[i]:.5f} | exact tokens: {bool(exact[i])}',fill='white')
        for col,(label,im) in enumerate((('Generated',generated_im),('Nearest training original',original),('Nearest training token reconstruction',reconstruction))):
            draw.text((col*256+3,i*285+16),label,fill='white');sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,i*285+29))
        row.update(nearest_filename=filename,nearest_features={f:entry[f] for f in fields},nearest_reconstructed_rgb_mse=float(best[i]),exact_training_token_copy=bool(exact[i]))
    sheet.save(out/'comparison.png')
    with (out/'ratings.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sample','group','sky_correct','landform_correct','ground_correct','water_correct','objects_correct','malformed_shapes','notes']);writer.writeheader()
        for i,r in enumerate(rows):writer.writerow(dict(sample=i+1,group=r['group']))
    report=dict(checkpoint=str(path),seed=seed,temperature=1.,top_k=50,training_exposure_by_available_manifest=exposure,nearest_search_training_images=len(training['tokens']),exact_token_copies=int(exact.sum()),diversity=diversity,examples=rows,
        limitations='Preliminary 3 samples per condition. No insertion models: direct AR Transformer only. Exposure audited across available dataset manifests; absent historical training sources cannot be ruled out. Nearest RGB search uses decoded current training tokens, with original and reconstructed neighbour displayed. No exact token copies does not rule out near-copying or memorization of learned parts. Pixel diversity can reflect noise and is not semantic success. Feature correctness requires visual review; ratings left blank rather than inferred from loss. Never retrains on test combinations.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Transformer generalization audit</h1><p>Three samples per condition: two familiar controls, one reserved combination, two absent object/ground combinations. Generated | nearest training original | nearest training token reconstruction. All 15 outputs shown. Copy/diversity statistics alone do not prove correct unseen-combination generation. See report.json and ratings.csv.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    state(status='completed',exact_token_copies=int(exact.sum()),samples=15,gallery=str(out/'index.html'))
    print(json.dumps(dict(exact_token_copies=int(exact.sum()),exposure=exposure,diversity=diversity)),flush=True)


if __name__=='__main__':main()
