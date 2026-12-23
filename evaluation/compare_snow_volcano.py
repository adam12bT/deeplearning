"""Fixed direct volcano+snow test, all day/night samples retained."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from transformer.landscape_diffusion import LandscapeDiffusion
from tokenizer.checkpoints import load_tokenizer


def main():
    torch.set_num_threads(4)
    out=Path('runs/snow_volcano_direct_comparison');out.mkdir(exist_ok=False)
    paths=dict(transformer='checkpoints/model_condition_consistency/best.pt',diffusion='checkpoints/landscape_diffusion_v1/best.pt')
    checkpoints={k:torch.load(v,map_location='cpu',weights_only=True) for k,v in paths.items()}
    meta=checkpoints['transformer']['conditions_metadata'];assert meta==checkpoints['diffusion']['conditions_metadata']
    fields=meta['condition_fields'];names=meta['condition_names']
    specs=[dict(sky=sky,landform='volcano',ground='snow',water='none',objects='none') for sky in ('day','night')]
    manifest=json.loads(Path('dataset_consistency_candidate/manifest.json').read_text())
    exposure=[{split:sum(e['split']==split and all(e[f]==s[f] for f in fields) for e in manifest) for split in ('train','val','test')} for s in specs]
    assert all(e['train']==0 for e in exposure)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');outputs={};identities={}
    for name in ('transformer','diffusion'):
        ck=checkpoints[name];identities[name]=dict(checkpoint=paths[name],sha256=hashlib.sha256(Path(paths[name]).read_bytes()).hexdigest(),epoch=ck['epoch'])
        if name=='transformer':
            model=CompositionalTransformer(CompositionalConfig(**ck['config'])).to(device).eval();codec=load_tokenizer(Path(ck['tokenizer']['checkpoint']),device)
        else:model=LandscapeDiffusion(**ck['config']).to(device).eval();codec=None
        model.load_state_dict(ck['model_state']);outputs[name]=[]
        for group,s in enumerate(specs):
            seed=763101+group*101;conditions=torch.tensor([[names[f].index(s[f]) for f in fields]]*4,device=device)
            with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                if name=='transformer':
                    torch.manual_seed(seed);tokens=model.generate(conditions,temperature=1.,top_k=50);pixels=codec.decode_from_indices(tokens.reshape(-1,32,32))
                else:pixels=model.sample(conditions,seed=seed,sampling_steps=100,guidance=2.)
            arrays=((pixels.float().permute(0,2,3,1).cpu().numpy()+1)*127.5).clip(0,255).round().astype('uint8');outputs[name].append(arrays)
            for i,array in enumerate(arrays):Image.fromarray(array).save(out/f'{name}_{s["sky"]}_{i+1}.png')
            print(name,s['sky'],'four samples complete',flush=True)
        del model,codec
    board=Image.new('RGB',(1024,1120),'#202128');draw=ImageDraw.Draw(board)
    for group,s in enumerate(specs):
        for row,name in enumerate(('transformer','diffusion')):
            y=(group*2+row)*280;draw.text((4,y+3),f'{name} | {s["sky"]} + volcano + snow | seed {763101+group*101}',fill='white')
            for i,array in enumerate(outputs[name][group]):board.paste(Image.fromarray(array).resize((256,256),Image.Resampling.NEAREST),(i*256,y+24))
    board.save(out/'comparison.png')
    report=dict(models=identities,scenes=specs,current_manifest_exposure=exposure,samples_per_request=4,seeds=[763101,763202],transformer=dict(temperature=1.,top_k=50),diffusion=dict(steps=100,guidance=2.),
        protocol='Direct whole-image generation, 16 fixed outputs. No procedural layouts/reference images, editing, masks, insertion, training or output filtering. Same requests/sample counts and seed integers, but equal seeds do not mean equivalent cross-architecture randomness. Only current manifest exposure counted. Evaluate recognizable volcano/lava AND snowy ground separately; a lava feature on rocky ground is not confirmed snow+volcano success. Four images per sky/model is preliminary; visual review is not a calibrated detector.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><body style="background:#202128;color:white;font-family:Arial"><h1>Direct volcano + snow comparison</h1><p>Four samples per sky/model. Day Transformer, day diffusion, night Transformer, night diffusion. No inserters or reference images. A volcano on substituted rocky ground does not count as a clear combined success.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body>',encoding='utf-8')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==identities[k]['sha256'] for k,p in paths.items())
    print(out/'index.html')


if __name__=='__main__':main()
