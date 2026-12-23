"""Frozen learned igloo insertion on unseen sand/rock backgrounds."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from datasets.generate_compositional import render_scene
from evaluation.fit_object_crops import CropRGBA,KINDS


def main():
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',default='checkpoints/object_crops_rgba/best.pt');parser.add_argument('--out',default='runs/igloo_dry_crop_transfer');args=parser.parse_args()
    out=Path(args.out);out.mkdir(exist_ok=True)
    if (out/'report.json').exists():raise RuntimeError('Completed transfer already exists')
    path=Path(args.checkpoint);identity=hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=CropRGBA().eval();model.load_state_dict(checkpoint['model_state'])
    board=Image.new('RGB',(768,8*280),'#202128');draw=ImageDraw.Draw(board);records=[]
    for i,(sky,ground) in enumerate((s,g) for s in ('dawn','day','night','sunset') for g in ('sand','rock')):
        labels=dict(sky=sky,landform='mountains',ground=ground,water='none',objects='none')
        im=render_scene(labels,743001+i,clean_edges=True,foreground_space=True)
        dry=(np.asarray(im.info['ground_mask'])>0)&(np.asarray(im.info['water_mask'])==0)
        # Conservative igloo footprint clearance; ground truth used for placement only,
        # never used to draw an igloo or provide its silhouette.
        candidates=[(x,b) for b in range(51,64) for x in range(16,49) if dry[b-14:b,x-11:x+12].all()]
        if not candidates:raise ValueError('No complete clear ground crop')
        x,b=min(candidates,key=lambda p:abs(p[0]-32)+abs(p[1]-60))
        left,top=x-16,b-24
        bg=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/127.5-1
        crop=bg[:,top:b,left:left+32][None]
        with torch.inference_mode():
            rgb,logits=model(bg[None],crop,torch.tensor([i//2]),torch.tensor([KINDS.index('igloo')]),torch.tensor([[20/32,11/24]]))
        alpha=logits[0,0]>=0;prediction=torch.where(alpha[None],rgb[0],crop[0])
        result=bg.clone();result[:,top:b,left:left+32]=prediction
        mask=torch.zeros((64,64),dtype=torch.bool);mask[top:b,left:left+32]=alpha
        assert torch.equal(result[:,~mask],bg[:,~mask])
        assert not (mask & ~torch.from_numpy(dry.copy())).any()
        output=Image.fromarray(((result.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
        im.save(out/f'{i+1:02d}_background.png');output.save(out/f'{i+1:02d}_igloo.png')
        draw.text((5,i*280+3),f'{sky} / {ground} + learned igloo | background / output / detail',fill='white')
        for col,img in enumerate((im,output)):board.paste(img.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
        board.paste(output.crop((left,top,left+32,b)).resize((256,192),Image.Resampling.NEAREST),(512,i*280+48))
        records.append(dict(**labels,requested_object='igloo',seed=743001+i,crop=[left,top,left+32,b],predicted_pixels=int(alpha.sum()),outside_alpha_unchanged=True))
    board.save(out/'comparison.png');board.crop((0,560,768,1120)).save(out/'day_preview.png')
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Igloo on sand and rock</h1><p>Frozen RGB crop model: eight predictions, no retraining. Procedural empty backgrounds. Placement and size supplied explicitly; renderer masks select clear ground. The neural network predicts igloo colors and alpha, with no source sprite pasted. Background | prediction | detail.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    (out/'report.json').write_text(json.dumps(dict(checkpoint=str(path),sha256=identity,training_updates=0,examples=records,limitation='Tests learned insertion on unseen ground colors; does not test autoregressive background generation or autonomous placement.'),indent=2))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==identity
    print(out/'index.html')


if __name__=='__main__':main()
