"""Fixed-noise sampling sweep; no model updates, masks or output rejection."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.landscape_diffusion import LandscapeDiffusion


SPECS=[('day','mountains','grass','river','none'),('sunset','volcano','rock','none','campsite'),
       ('day','mountains','snow','frozen_lake','igloo'),('night','plains','snow','frozen_lake','igloo_trees'),
       ('night','mountains','snow','none','igloo'),('day','mountains','snow','river','none'),
       ('night','plains','snow','none','campsite')]


def main():
    torch.set_num_threads(4)
    out=Path('runs/diffusion_sampling_sweep_v1');out.mkdir(exist_ok=False)
    def status(**kw):(out/'status.json').write_text(json.dumps(kw,indent=2))
    checkpoint=Path('checkpoints/landscape_diffusion_v1/best.pt');identity=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=LandscapeDiffusion(**saved['config']).to(device).eval();model.load_state_dict(saved['model_state'])
    meta=saved['conditions_metadata'];fields=meta['condition_fields'];names=meta['condition_names']
    conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in SPECS],device=device)
    seeds=[761101,761102];guidances=[1.,1.5,2.,3.];steps_list=[100,200]
    outputs={};timings=[]
    # Warmup is excluded from timing.
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        model(torch.zeros(7,3,64,64,device=device),torch.full((7,),500,device=device,dtype=torch.long),conditions)
    for steps in steps_list:
        for guidance in guidances:
            key=f'steps{steps}_cfg{guidance:g}';outputs[key]=[];durations=[]
            for seed in seeds:
                status(status='sampling',steps=steps,guidance=guidance,seed=seed,settings_completed=len(timings),total_settings=8)
                if device.type=='cuda':torch.cuda.synchronize()
                start=time.perf_counter()
                with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                    pixels=model.sample(conditions,seed=seed,sampling_steps=steps,guidance=guidance)
                if device.type=='cuda':torch.cuda.synchronize()
                durations.append(time.perf_counter()-start)
                arrays=((pixels.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8');outputs[key].append(arrays)
                for scene,array in enumerate(arrays):Image.fromarray(array).save(out/f'{key}_seed{seed}_scene{scene+1:02d}.png')
            diversity=[float(np.abs(outputs[key][0][i].astype('float32')-outputs[key][1][i].astype('float32')).mean()/255) for i in range(7)]
            timings.append(dict(steps=steps,guidance=guidance,batch_size=7,seconds_per_batch=durations,mean_seconds_per_image=float(np.mean(durations)/7),two_seed_rgb_l1_by_scene=diversity))
            print(key,'seconds/batch',durations,flush=True)
    html=['<!doctype html><meta charset="utf-8"><body style="background:#202128;color:white;font-family:Arial"><h1>Diffusion sampling: 112 fixed outputs</h1><p>No training. Columns guidance 1, 1.5, 2, 3. Rows: 100 steps seed A/B, then 200 steps seed A/B. Same initial noise for every setting, within seed and scene. Seven fixed requests, no masks or reference images. Stronger guidance may sacrifice variety; more steps do not guarantee quality. All outputs shown.</p>']
    for scene,spec in enumerate(SPECS):
        board=Image.new('RGB',(1024,4*280),'#202128');draw=ImageDraw.Draw(board)
        for si,steps in enumerate(steps_list):
            for ni,seed in enumerate(seeds):
                row=si*2+ni
                for col,guidance in enumerate(guidances):
                    key=f'steps{steps}_cfg{guidance:g}';im=Image.fromarray(outputs[key][ni][scene]);x=col*256;y=row*280
                    draw.text((x+3,y+3),f'{steps} steps | CFG {guidance:g} | seed {seed}',fill='white');board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
        file=f'scene_{scene+1:02d}.png';board.save(out/file)
        html.append(f'<h2>{scene+1}: '+ ' / '.join(spec)+f'</h2><img src="{file}" style="max-width:100%;image-rendering:pixelated">')
    report=dict(checkpoint=str(checkpoint),sha256=identity,epoch=saved['epoch'],specs=[dict(zip(fields,s)) for s in SPECS],seeds=seeds,guidance=guidances,sampling_steps=steps_list,images=112,timings=timings,
        protocol='Existing best model frozen. Seven requests x two noise seeds x eight settings. Batch order/shape/seeds identical across settings; deterministic DDIM uses same initial Gaussian noise. Direct whole-image generation only, no target image/mask, insertion, procedural layout or reranking. Two seeds per prompt is a small development test; descriptive diversity and timing are not semantic quality scores. Familiar and held-out prompts must be judged separately; sampling changes do not constitute new training.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text(''.join(html)+'</body>',encoding='utf-8')
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==identity
    status(status='completed',images=112,gallery=str(out/'index.html'));print(out/'index.html',flush=True)


if __name__=='__main__':main()
