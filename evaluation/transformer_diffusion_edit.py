"""No-training, no-mask img2img experiment using the existing landscape DDPM."""
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from transformer.landscape_diffusion import LandscapeDiffusion
from tokenizer.checkpoints import load_tokenizer


@torch.inference_mode()
def edit(model,background,conditions,strength,seed=758201,steps=60,guidance=2.):
    generator=torch.Generator(device=background.device).manual_seed(seed)
    first=round((model.steps-1)*strength)
    noise=torch.randn(background.shape,device=background.device,generator=generator)
    time=torch.full((len(background),),first,device=background.device,dtype=torch.long)
    x,_=model.corrupt(background,time,noise)
    times=torch.linspace(first,0,steps).round().long().unique_consecutive().tolist()
    for index,t in enumerate(times):
        time=torch.full((len(x),),t,device=x.device,dtype=torch.long)
        both=model(torch.cat((x,x)),torch.cat((time,time)),torch.cat((conditions,conditions)),
                   torch.tensor([False,True],device=x.device).repeat_interleave(len(x)))
        conditional,unconditional=both.chunk(2);v=unconditional+guidance*(conditional-unconditional)
        a=model.alpha_bar[t];clean=(a.sqrt()*x-(1-a).sqrt()*v).clamp(-1,1)
        if index==len(times)-1:x=clean
        else:
            eps=(x-a.sqrt()*clean)/(1-a).sqrt();next_a=model.alpha_bar[times[index+1]]
            x=next_a.sqrt()*clean+(1-next_a).sqrt()*eps
    return x.clamp(-1,1)


def main():
    torch.set_num_threads(4);out=Path('runs/transformer_diffusion_edit');out.mkdir(exist_ok=False)
    paths=dict(transformer='checkpoints/model_condition_consistency/best.pt',diffusion='checkpoints/landscape_diffusion_v1/best.pt')
    hashes={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in paths.items()}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    a=torch.load(paths['transformer'],map_location='cpu',weights_only=True)
    meta=a['conditions_metadata'];fields=meta['condition_fields'];names=meta['condition_names']
    scene=dict(sky='day',landform='mountains',ground='snow',water='none',objects='none')
    conditions=torch.tensor([[names[f].index(scene[f]) for f in fields]],device=device)
    model=CompositionalTransformer(CompositionalConfig(**a['config'])).to(device).eval();model.load_state_dict(a['model_state'])
    codec=load_tokenizer(Path(a['tokenizer']['checkpoint']),device);torch.manual_seed(758101)
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):tokens=model.generate(conditions).reshape(1,32,32)
    with torch.inference_mode():background=codec.decode_from_indices(tokens).float()
    del model,codec
    d=torch.load(paths['diffusion'],map_location='cpu',weights_only=True);assert d['conditions_metadata']==meta
    diffusion=LandscapeDiffusion(**d['config']).to(device).eval();diffusion.load_state_dict(d['model_state'])
    requested={**scene,'water':'river'};target=torch.tensor([[names[f].index(requested[f]) for f in fields]],device=device)
    images=[background[0].cpu()];records=[]
    for strength in (.3,.55,.8):
        with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            result=edit(diffusion,background,target,strength)
        images.append(result[0].float().cpu());records.append(dict(strength=strength,rgb_change_mae_255=float((result-background).abs().mean()*127.5)))
        print(f'Completed strength {strength}',flush=True)
    board=Image.new('RGB',(1024,280),'#202128');draw=ImageDraw.Draw(board)
    labels=['Transformer: snow, no river','Diffusion edit strength 0.30','Diffusion edit strength 0.55','Diffusion edit strength 0.80']
    for i,(pixels,label) in enumerate(zip(images,labels)):
        im=Image.fromarray(((pixels.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
        im.save(out/f'{i:02d}.png');draw.text((i*256+3,4),label,fill='white');board.paste(im.resize((256,256),Image.Resampling.NEAREST),(i*256,24))
    board.save(out/'comparison.png')
    (out/'report.json').write_text(json.dumps(dict(models=paths,sha256=hashes,background_request=scene,edit_request=requested,background_seed=758101,edit_noise_seed=758201,updates=0,steps=60,guidance=2.,variants=records,
        protocol='Real Transformer-generated empty snowy landscape initializes diffusion through forward noising at three strengths. Existing whole-image v-prediction model then performs conditional deterministic DDIM denoising requesting river. No masks, procedural RGB, target river geometry, external insertion, or training. Same edit noise seed across strengths. Not a trained paired editor, so context preservation and river insertion are not guaranteed. All outputs shown.'),indent=2))
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Transformer terrain to diffusion river request</h1><p>No training, masks, procedural reference image or river insertion. Left: original Transformer image. Right: three whole-image diffusion editing strengths. Existing diffusion model was not trained as a paired editor; all pixels may change.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>',encoding='utf-8')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==hashes[k] for k,p in paths.items())
    print(out/'index.html')


if __name__=='__main__':main()
