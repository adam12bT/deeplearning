"""Fixed whole-landscape diffusion versus original Transformer, inference only."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.landscape_diffusion import LandscapeDiffusion
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4)
    out=Path('runs/landscape_diffusion_v1/comparison');out.mkdir(exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dp=Path('checkpoints/landscape_diffusion_v1/best.pt');ap=Path('checkpoints/model_condition_consistency/best.pt')
    d=torch.load(dp,map_location='cpu',weights_only=True);a=torch.load(ap,map_location='cpu',weights_only=True)
    assert d['conditions_metadata']==a['conditions_metadata']
    fields=a['conditions_metadata']['condition_fields'];names=a['conditions_metadata']['condition_names']
    specs=[('day','mountains','grass','river','none'),('day','mountains','snow','none','igloo'),('day','mountains','sand','none','trees'),('day','mountains','snow','river','none'),('night','mountains','snow','river','none'),('night','plains','snow','none','campsite')]
    conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in specs for _ in range(3)],device=device)
    dm=LandscapeDiffusion(**d['config']).to(device).eval();dm.load_state_dict(d['model_state']);diffusion=[]
    for start in range(0,len(conditions),6):
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            diffusion.append(dm.sample(conditions[start:start+6],seed=754401+start,sampling_steps=100,guidance=2.).float().cpu())
    diffusion=torch.cat(diffusion);del dm
    model=CompositionalTransformer(CompositionalConfig(**a['config'])).to(device).eval();model.load_state_dict(a['model_state'])
    codec=load_tokenizer(Path(a['tokenizer']['checkpoint']),device);torch.manual_seed(754501)
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):tokens=model.generate(conditions).reshape(-1,32,32)
    with torch.inference_mode():ar=codec.decode_from_indices(tokens).float().cpu()
    sheet=Image.new('RGB',(768,len(specs)*560),'#202128');draw=ImageDraw.Draw(sheet)
    for group,spec in enumerate(specs):
        for row,(tag,images) in enumerate((('Transformer',ar),('Diffusion',diffusion))):
            y=group*560+row*280;draw.text((4,y+3),tag+' | '+' / '.join(spec),fill='white')
            for j in range(3):
                i=group*3+j;im=Image.fromarray(((images[i].permute(1,2,0).numpy()+1)*127.5).clip(0,255).round().astype('uint8'))
                im.save(out/f'{tag.lower()}_{i+1:02d}.png');sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(j*256,y+24))
    sheet.save(out/'comparison.png')
    report=dict(transformer=str(ap),diffusion=str(dp),diffusion_best_epoch=d['epoch'],specs=[dict(zip(fields,s)) for s in specs],samples_per_condition=3,diffusion_sampling_steps=100,guidance=2.,transformer_temperature=1.,transformer_top_k=50,
        limitations='Same requested conditions and original training split, different training objectives/history and compute. Unseen combinations never used for checkpoint selection. No automatic feature-presence claims or cross-model loss comparison. All outputs shown; compare river continuity, ground preservation, object presence, malformed shapes, variety and native-pixel sharpness. Early familiar previews are not evidence of held-out success.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Whole-landscape diffusion versus Transformer</h1><p>Three samples per request. Transformer row then diffusion row. Familiar controls first; held-out snow+river and snow+campsite last. All outputs shown, no cherry-picking. Losses across architectures are not comparable.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    print(out/'index.html',flush=True)


if __name__=='__main__':main()
