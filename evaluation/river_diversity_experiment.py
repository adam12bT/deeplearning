"""Bounded river-layout fine-tune with empty snow+river kept strictly unseen."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw
import torch
from datasets.generate_compositional import render_scene
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4)
    run=Path('runs/river_diversity_experiment');run.mkdir(exist_ok=False)
    root=Path('dataset_river_diversity_pilot');root.mkdir(exist_ok=False)
    tokens=Path('checkpoints/tokens_river_diversity_pilot');out=Path('checkpoints/river_diversity_pilot')
    parent=Path('checkpoints/model_condition_consistency/best.pt');digest=hashlib.sha256(parent.read_bytes()).hexdigest()
    def state(**kw):(run/'experiment_status.json').write_text(json.dumps(kw,indent=2))
    state(status='building_data')
    source=Path('dataset_consistency_candidate');schema=json.loads((source/'schema.json').read_text());fields=schema['condition_fields']
    schema['heldout_rules'] += [dict(ground='snow',water='river')]
    schema['generator']='evaluation/river_diversity_experiment.py';schema['experiment']='Diverse nonsnow river/no-water pairs plus original object replay'
    rows=[];rng=random.Random(753101);group_splits={}
    for sky,land,ground in itertools.product(schema['condition_names']['sky'],('plains','mountains','volcano'),('grass','sand','rock')):
        base=dict(sky=sky,landform=land,ground=ground,objects='none')
        if any(all(base.get(k)==v for k,v in rule.items()) for rule in schema['heldout_rules']):continue
        for j in range(16):
            split='train' if j<12 else 'val';seed=rng.randrange(2**32);group=f'river_{seed}'
            style=dict(start=rng.randint(14,50),bend=rng.randint(-18,18),amplitude=rng.uniform(-8,8),width=rng.randint(5,15),frequency=rng.uniform(.7,2.3))
            for water in ('none','river'):
                labels=dict(**base,water=water)
                im=render_scene(labels,seed,clean_edges=True,foreground_space=True,river_style=style if water=='river' else None)
                filename=f'{group}_{water}.png';path=Path(split)/filename;(root/path.parent).mkdir(exist_ok=True)
                im.save(root/path);rows.append(dict(**labels,filename=filename,path=path.as_posix(),split=split,seed=seed,matched_group=group,river_style=style if water=='river' else None))
            group_splits[group]=split
    # Replay whole matched groups, sampled independently inside their original split.
    original=json.loads((source/'manifest.json').read_text());groups={}
    for e in original:groups.setdefault(e['matched_group'],[]).append(e)
    replay={}
    for split,n in [('train',408),('val',136),('test',32)]:
        candidates=[g for g in groups.values() if g[0]['split']==split]
        rng.shuffle(candidates);selected=[]
        for group in candidates:
            if len(selected)>=n:break
            selected.extend(group)
        replay[split]=len(selected)
        for e in selected:
            entry=dict(e);entry['path']=(Path(split)/e['filename']).as_posix();(root/split).mkdir(exist_ok=True)
            shutil.copy2(source/e['path'],root/entry['path']);rows.append(entry)
    assert not any(e['ground']=='snow' and e['water']=='river' for e in rows if e['split'] in ('train','val'))
    assignments={}
    for e in rows:
        group=e['matched_group'];assignments.setdefault(group,set()).add(e['split'])
    assert all(len(s)==1 for s in assignments.values())
    schema['allowed_combinations']=[dict(zip(fields,k)) for k in sorted({tuple(e[f] for f in fields) for e in rows})]
    (root/'schema.json').write_text(json.dumps(schema,indent=2));(root/'manifest.json').write_text(json.dumps(rows,indent=2))
    # Preview fixed layouts before training; all native 64x64.
    examples=[e for e in rows if e.get('river_style')][:12];sheet=Image.new('RGB',(1024,3*280),'#202128');d=ImageDraw.Draw(sheet)
    for i,e in enumerate(examples):
        x=i%4*256;y=i//4*280;d.text((x+2,y+3),f'{e["sky"]}/{e["ground"]}, width={e["river_style"]["width"]}',fill='white')
        with Image.open(root/e['path']) as im:sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
    sheet.save(run/'dataset_preview.png')
    p=torch.load(parent,map_location='cpu',weights_only=True)
    commands=[['-m','training.extract_tokens','--manifest',str(root/'manifest.json'),'--search-root',str(root),'--checkpoint',p['tokenizer']['checkpoint'],'--output-dir',str(tokens),'--batch-size','32'],
        ['-m','training.train_compositional','--tokens-dir',str(tokens),'--out-dir',str(out),'--run-dir',str(run),'--init-from',str(parent),'--epochs','6','--patience','2','--batch-size','16','--lr','0.00003','--warmup-steps','20','--seed','753201']]
    for stage,command in zip(('extracting_tokens','training'),commands):
        state(status=stage)
        with (run/(stage+'.log')).open('w') as log:subprocess.run([sys.executable,'-u',*command],stdout=log,stderr=subprocess.STDOUT,check=True)
        print(stage,'completed',flush=True)
    state(status='generating_before_after')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');codec=load_tokenizer(Path(p['tokenizer']['checkpoint']),device)
    names=p['conditions_metadata']['condition_names']
    specs=[dict(sky='day',landform='mountains',ground='grass',water='river',objects='none'),dict(sky='day',landform='mountains',ground='snow',water='river',objects='none'),dict(sky='night',landform='mountains',ground='snow',water='river',objects='none'),dict(sky='day',landform='mountains',ground='snow',water='none',objects='igloo')]
    conditions=torch.tensor([[names[f].index(s[f]) for f in fields] for s in specs for _ in range(3)],device=device)
    images=[]
    for tag,path in [('before',parent),('after',out/'best.pt')]:
        ck=torch.load(path,map_location='cpu',weights_only=True);model=CompositionalTransformer(CompositionalConfig(**ck['config'])).to(device).eval();model.load_state_dict(ck['model_state']);torch.manual_seed(753301)
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            grid=model.generate(conditions).reshape(-1,32,32)
        with torch.inference_mode():pixels=((codec.decode_from_indices(grid)+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
        images.append(pixels)
        for i,array in enumerate(pixels):Image.fromarray(array).save(run/f'{tag}_{i+1:02d}.png')
        del model;print(tag,'samples completed',flush=True)
    board=Image.new('RGB',(768,4*560),'#202128');d=ImageDraw.Draw(board)
    for g,s in enumerate(specs):
        for phase,tag in enumerate(('before','after')):
            y=g*560+phase*280;d.text((4,y+3),f'{tag} | {s["sky"]}/{s["ground"]}/{s["water"]}/{s["objects"]}',fill='white')
            for j in range(3):board.paste(Image.fromarray(images[phase][g*3+j]).resize((256,256),Image.Resampling.NEAREST),(j*256,y+24))
    board.save(run/'comparison.png')
    report=dict(parent=str(parent),parent_sha256=digest,candidate=str(out/'best.pt'),train_images=sum(e['split']=='train' for e in rows),val_images=sum(e['split']=='val' for e in rows),replay=replay,test_specs=specs,test_seed=753301,
        protocol='Separate warm-start, unchanged tokenizer. River/no-water pairs vary start, bend, wave amplitude, width and frequency; nonsnow only. Original whole-group replay preserves other categories. Train/validation background groups disjoint. Snow+river excluded. At most six epochs, patience two, parent baseline retained if no validation improvement. Candidate selected on familiar validation CE, never snow+river outputs. Three samples per test condition before/after; no insertion model, no output filtering. Higher sampling diversity or lower CE alone is not evidence of compositional success.')
    (run/'report.json').write_text(json.dumps(report,indent=2));(run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>River diversity experiment</h1><p>Before/after on the same fixed requests and seed. Three samples each; all shown. Snow+river excluded from training. Familiar grass+river and snow+igloo controls included.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"><h2>New training layouts</h2><img src="dataset_preview.png" style="max-width:100%"></body></html>')
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==digest
    state(status='completed',gallery=str(run/'index.html'));print('Experiment completed',flush=True)


if __name__=='__main__':main()
