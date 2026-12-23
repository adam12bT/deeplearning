"""Frozen original versus independent-control diffusion, direct generation only."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.landscape_diffusion import LandscapeDiffusion


def main():
    torch.set_num_threads(4);out=Path('runs/diffusion_independent_controls/comparison');out.mkdir(exist_ok=False)
    paths=dict(original='checkpoints/landscape_diffusion_v1/best.pt',candidate='checkpoints/diffusion_independent_controls/best.pt')
    specs=[('day','plains','grass','none','campsite'),('night','plains','rock','none','campsite'),('day','mountains','snow','none','igloo'),('day','plains','snow','none','campsite'),('night','plains','snow','none','campsite')]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');outputs={};epochs={}
    for tag,path in paths.items():
        saved=torch.load(path,map_location='cpu',weights_only=True);meta=saved['conditions_metadata'];fields=meta['condition_fields'];names=meta['condition_names']
        conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in specs for _ in range(4)],device=device)
        model=LandscapeDiffusion(**saved['config']).to(device).eval();model.load_state_dict(saved['model_state']);epochs[tag]=saved['epoch'];arrays=[]
        for start in range(0,20,4):
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):pixels=model.sample(conditions[start:start+4],seed=765301+start,sampling_steps=100,guidance=2.)
            array=((pixels.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8');arrays.extend(array)
        outputs[tag]=arrays
        for i,array in enumerate(arrays):Image.fromarray(array).save(out/f'{tag}_{i+1:02d}.png')
        del model
    board=Image.new('RGB',(1024,5*560),'#202128');draw=ImageDraw.Draw(board)
    for group,spec in enumerate(specs):
        for row,tag in enumerate(paths):
            y=group*560+row*280;draw.text((4,y+3),tag+' | '+' / '.join(spec),fill='white')
            for j in range(4):board.paste(Image.fromarray(outputs[tag][group*4+j]).resize((256,256),Image.Resampling.NEAREST),(j*256,y+24))
    board.save(out/'comparison.png')
    (out/'report.json').write_text(json.dumps(dict(models=paths,epochs=epochs,specs=specs,samples_per_scene=4,steps=100,guidance=2.,protocol='Same seeds per scene before/after, all 40 direct diffusion outputs retained. Familiar controls first, held-out snow+campsite last. No reference images, spatial masks, layouts, pasted objects or output filtering. Candidate epoch0 means familiar validation did not justify a trained checkpoint.'),indent=2))
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Independent-control diffusion: before/after</h1><p>Original then candidate for each request. All outputs generated directly from noise with scene controls only. Familiar campsite and igloo controls precede held-out snow+campsite tests. No inference masks or insertion.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>',encoding='utf-8')
    print(out/'index.html')


if __name__=='__main__':main()
