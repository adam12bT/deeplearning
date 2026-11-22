"""Fixed direct-generation comparison, native images, timing and blinded review."""
import csv
import hashlib
import html
import itertools
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.landscape_diffusion import LandscapeDiffusion
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from tokenizer.checkpoints import load_tokenizer


SPECS=[('day','mountains','grass','river','none'),('night','mountains','grass','river','trees'),
       ('day','plains','sand','ocean','trees'),('sunset','volcano','rock','none','campsite'),
       ('night','plains','grass','none','settlement'),('day','mountains','sand','lake','trees'),
       ('day','mountains','snow','frozen_lake','igloo'),('night','plains','snow','frozen_lake','igloo_trees'),
       ('night','mountains','snow','none','igloo'),('day','mountains','snow','river','none'),
       ('night','plains','snow','none','campsite'),('day','plains','sand','none','igloo')]


def main():
    torch.set_num_threads(4)
    out=Path('runs/full_model_comparison_v1');out.mkdir(exist_ok=False)
    def status(**kw):(out/'status.json').write_text(json.dumps(kw,indent=2))
    paths=dict(transformer='checkpoints/model_condition_consistency/best.pt',diffusion='checkpoints/landscape_diffusion_v1/best.pt')
    checkpoints={k:torch.load(p,map_location='cpu',weights_only=True) for k,p in paths.items()}
    meta=checkpoints['transformer']['conditions_metadata'];assert meta==checkpoints['diffusion']['conditions_metadata']
    fields=meta['condition_fields'];names=meta['condition_names'];device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=json.loads(Path('dataset_consistency_candidate/manifest.json').read_text());scenes=[]
    for i,s in enumerate(SPECS):
        features=dict(zip(fields,s));counts={split:sum(e['split']==split and all(e[f]==features[f] for f in fields) for e in manifest) for split in ('train','val','test')}
        scenes.append(dict(id=i+1,features=features,split_counts=counts,stratum='familiar' if counts['train'] else 'unseen_combination'))
    report=dict(models={},scenes=scenes,samples_per_scene=4,timing={},diversity={},device=str(device),
        protocol='Fixed 12 prompts, 4 samples per prompt/model. All 96 outputs retained. Direct whole-image generation only: no reference images, procedural maps, editing/insertion, or reranking. One preset per architecture frozen before results: AR temperature1/top-k50, diffusion100-step DDIM/CFG2. Same current training membership, but training histories, balancing, architectures and compute differ. This compares present checkpoints, not architecture potential. Validation losses across objectives are not comparable. Batch-four synchronized wall time includes token decoding for AR; model loading and saving excluded. RGB diversity/edge statistics are descriptive, not quality scores. Blinded IDs shuffled deterministically; ratings require review, no automatic semantic detector.')
    arrays={};review=[]
    for model_name in ('transformer','diffusion'):
        ck=checkpoints[model_name]
        if model_name=='transformer':
            model=CompositionalTransformer(CompositionalConfig(**ck['config'])).to(device).eval();codec=load_tokenizer(Path(ck['tokenizer']['checkpoint']),device)
        else:model=LandscapeDiffusion(**ck['config']).to(device).eval();codec=None
        model.load_state_dict(ck['model_state'])
        report['models'][model_name]=dict(checkpoint=paths[model_name],sha256=hashlib.sha256(Path(paths[model_name]).read_bytes()).hexdigest(),epoch=ck['epoch'],parameters=sum(p.numel() for p in model.parameters()),state_tensor_MB=sum(v.numel()*v.element_size() for v in ck['model_state'].values())/1048576)
        # Small warmup excludes first-use kernels from the generation timing.
        if model_name=='transformer':
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):model._hidden(torch.empty((4,0),dtype=torch.long,device=device),torch.zeros(4,5,dtype=torch.long,device=device))
        else:
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):model(torch.zeros(4,3,64,64,device=device),torch.full((4,),500,dtype=torch.long,device=device),torch.zeros(4,5,dtype=torch.long,device=device))
        timings=[];model_arrays=[];diversity=[]
        for group,spec in enumerate(SPECS):
            seed=760101+group*101
            cond=torch.tensor([[names[f].index(v) for f,v in zip(fields,spec)]]*4,device=device)
            status(status='generating',model=model_name,scene=group+1,total_scenes=12)
            if device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                if model_name=='transformer':
                    torch.manual_seed(seed);tokens=model.generate(cond,temperature=1.,top_k=50)
                    pixels=codec.decode_from_indices(tokens.reshape(-1,32,32))
                else:pixels=model.sample(cond,seed=seed,sampling_steps=100,guidance=2.)
            if device.type=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-start;timings.append(seconds)
            images=((pixels.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8')
            model_arrays.append(images)
            rgb=images.astype('float32')/255
            diversity.append(dict(scene=group+1,unique_images=len({x.tobytes() for x in images}),mean_pairwise_rgb_l1=float(np.mean([np.abs(rgb[a]-rgb[b]).mean() for a,b in itertools.combinations(range(4),2)]))))
            for j,array in enumerate(images):
                filename=f'{model_name}_{group+1:02d}_{j+1}.png';Image.fromarray(array).save(out/filename)
                blind=hashlib.sha256(f'blind760001/{model_name}/{group}/{j}'.encode()).hexdigest()[:12]
                review.append(dict(sample_id=blind,model=model_name,scene=group+1,sample=j+1,stratum=scenes[group]['stratum'],request=' / '.join(spec),image=filename,seed=seed,
                    sky_correct='',landform_correct='',ground_correct='',water_correct='',objects_correct='',shape_defect='',detail_score_0_2='',overall_score_0_2='',notes=''))
            print(f'{model_name} scene {group+1}/12 | batch4 {seconds:.2f}s',flush=True)
        arrays[model_name]=model_arrays;report['timing'][model_name]=dict(batch_size=4,per_scene_batch_seconds=timings,median_batch_seconds=float(np.median(timings)),mean_seconds_per_image=float(np.mean(timings)/4),note='Batch throughput, not isolated single-image latency; no serving/queue overhead.')
        report['diversity'][model_name]=diversity
        del model,codec
        if device.type=='cuda':torch.cuda.empty_cache()
    cards=[]
    for group,spec in enumerate(SPECS):
        sheet=Image.new('RGB',(1024,560),'#202128');draw=ImageDraw.Draw(sheet)
        for row,name in enumerate(('transformer','diffusion')):
            draw.text((4,row*280+3),f'{name} | scene {group+1} | {scenes[group]["stratum"]} | '+' / '.join(spec),fill='white')
            for j,array in enumerate(arrays[name][group]):sheet.paste(Image.fromarray(array).resize((256,256),Image.Resampling.NEAREST),(j*256,row*280+24))
        filename=f'scene_{group+1:02d}.png';sheet.save(out/filename)
        cards.append(f'<h2>{group+1}: {html.escape(" / ".join(spec))}</h2><p>{scenes[group]["stratum"]}; training count {scenes[group]["split_counts"]["train"]}</p><img src="{filename}" style="max-width:100%;image-rendering:pixelated">')
    review.sort(key=lambda r:r['sample_id'])
    with (out/'ratings.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(review[0]));writer.writeheader();writer.writerows(review)
    blinded=[]
    for row in review:
        blinded.append(f'<article><h3>{row["sample_id"]}</h3><p>{html.escape(row["request"])}</p><img src="{row["image"]}" width="256" style="image-rendering:pixelated"></article>')
    (out/'blind_review.html').write_text('<!doctype html><meta charset="utf-8"><title>Blind review</title><style>body{background:#202128;color:white;font:16px Arial}main{display:flex;flex-wrap:wrap;gap:16px}article{width:270px;border:1px solid #555;padding:12px}</style><h1>Blinded generation review</h1><p>Model names hidden in cards. Record sample IDs and judgments independently before opening the revealed comparison.</p><main>'+''.join(blinded)+'</main>',encoding='utf-8')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><body style="background:#202128;color:white;font-family:Arial"><h1>Transformer vs diffusion: 96 fixed outputs</h1><p>Top row Transformer; bottom diffusion. All outputs shown. Four samples per request, no insertion or procedural layout. <a href="blind_review.html">Blinded review</a>. No automatic feature scores; see ratings.csv and report.json.</p>'+''.join(cards)+'</body>',encoding='utf-8')
    status(status='completed',images=96,gallery=str(out/'index.html'));print(json.dumps(report['timing']),flush=True)


if __name__=='__main__':main()
