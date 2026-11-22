"""Broader selection among finalists from the complete local checkpoint audit."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image, ImageDraw
from evaluation.full_model_comparison import SPECS
from transformer.landscape_diffusion import LandscapeDiffusion
from transformer.compositional import CompositionalConfig, CompositionalTransformer
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4)
    out=Path('runs/deployment_selection_v2');out.mkdir(exist_ok=False)
    specs=SPECS+[('day','volcano','snow','none','none')]
    paths=dict(diffusion_current='checkpoints/diffusion_independent_controls/best.pt',
               diffusion_original='checkpoints/landscape_diffusion_v1/best.pt',
               ar_composition='checkpoints/model_composition_pilot/best.pt',
               ar_consistency='checkpoints/model_condition_consistency/best.pt')
    previous=Path('runs/full_model_comparison_v1')
    old=json.loads((previous/'report.json').read_text())
    report=dict(models={},specs=specs,samples_per_scene=4,protocol='Finalists from 65-file audit and 126-image screening. 13 fixed scenes, 4 samples each. Existing original-diffusion/consistency outputs reused only after checkpoint SHA verification; same controls, batch size, seeds and sampling presets. All outputs retained. Assistant qualitative review, not independent human ratings. No training, layouts, insertion or output filtering. Selection priorities: requested-feature presence and coherent shapes on familiar scenes, then held-out transfer, then speed. Raw training losses not ranked across objectives.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for name,path in paths.items():
        p=Path(path);sha=hashlib.sha256(p.read_bytes()).hexdigest()
        ck=torch.load(p,map_location='cpu',weights_only=True)
        report['models'][name]=dict(checkpoint=path,sha256=sha,epoch=ck['epoch'])
        alias={'diffusion_original':'diffusion','ar_consistency':'transformer'}.get(name)
        reuse=alias is not None and old['models'][alias]['sha256']==sha
        if name.startswith('diffusion'):model=LandscapeDiffusion(**ck['config']).to(device).eval();codec=None
        else:
            model=CompositionalTransformer(CompositionalConfig(**ck['config'])).to(device).eval()
            codec=load_tokenizer(Path(ck['tokenizer']['checkpoint']),device)
        model.load_state_dict(ck['model_state'])
        fields=ck['conditions_metadata']['condition_fields'];names=ck['conditions_metadata']['condition_names']
        for i,spec in enumerate(specs):
            if reuse and i<12:
                for j in range(4):shutil.copy2(previous/f'{alias}_{i+1:02d}_{j+1}.png',out/f'{name}_{i+1:02d}_{j+1}.png')
                continue
            seed=760101+i*101;c=torch.tensor([[names[f].index(v) for f,v in zip(fields,spec)]]*4,device=device)
            torch.manual_seed(seed)
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                if codec is None:x=model.sample(c,seed=seed,sampling_steps=100,guidance=2.)
                else:
                    tokens=model.generate(c,temperature=1.,top_k=50)
                    x=codec.decode_from_indices(tokens.reshape(4,*ck['tokenizer']['grid']))
            arrays=((x.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8')
            for j,a in enumerate(arrays):Image.fromarray(a).save(out/f'{name}_{i+1:02d}_{j+1}.png')
            print(name,i+1,'/13',flush=True)
        del model,codec
        if device.type=='cuda':torch.cuda.empty_cache()
        (out/'report.json').write_text(json.dumps(report,indent=2))
    cards=[]
    for i,spec in enumerate(specs):
        sheet=Image.new('RGB',(768,4*220),'#202128');draw=ImageDraw.Draw(sheet)
        for row,name in enumerate(paths):
            y=row*220;draw.text((4,y+3),name+' | '+' / '.join(spec),fill='white')
            for j in range(4):
                with Image.open(out/f'{name}_{i+1:02d}_{j+1}.png') as im:sheet.paste(im.resize((192,192),Image.Resampling.NEAREST),(j*192,y+24))
        sheet.save(out/f'scene_{i+1:02d}.png')
        cards.append(f'<h2>Scene {i+1}: {" / ".join(spec)}</h2><img src="scene_{i+1:02d}.png">')
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Deployment selection: all 208 outputs</h1><p>Current diffusion, original diffusion, composition Transformer, consistency Transformer. Four samples per scene. No filtering.</p>'+''.join(cards)+'</body></html>',encoding='utf-8')
    print('DONE 208 outputs',flush=True)


if __name__=='__main__':main()
