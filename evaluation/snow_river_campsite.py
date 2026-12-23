"""Inference-only terrain renderer + campsite inserter, with explicit safe masks."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from evaluation.layout_terrain_pilot import layout,SKIES
from evaluation.refine_layout_terrain import detail_map
from transformer.layout_terrain_details import DetailedTerrain
from transformer.anchored_rgba import AnchoredRGBA


def main():
    torch.set_num_threads(4)
    out=Path('runs/snow_river_campsite_render');out.mkdir(exist_ok=False)
    renderer=DetailedTerrain().eval();renderer.load_state_dict(torch.load('checkpoints/layout_terrain_refined_aligned/best.pt',map_location='cpu',weights_only=True)['model_state'])
    inserter=AnchoredRGBA().eval();inserter.load_state_dict(torch.load('checkpoints/anchored_rgba_pilot/model.pt',map_location='cpu',weights_only=True)['model_state'])
    board=Image.new('RGB',(768,4*280),'#202128');draw=ImageDraw.Draw(board);records=[]
    for row,i in enumerate((1,2,5,6)):
        sky=SKIES[i%4];seed=956101+i*173;c,w,dry,water=layout(seed,sky,'river');_,_,fullground,_=layout(seed,sky,'none')
        details=detail_map(seed,fullground)
        with torch.inference_mode():background=renderer(c[None],w[None],dry[None],water[None],torch.tensor([i%4]),torch.tensor([3]),details[None])[0]
        safe=(dry[0].bool()&~water[0].bool())
        candidates=[(x,y) for y in range(46,61) for x in range(6,51) if bool(safe[y-13:y+4,x-6:x+14].all())]
        if not candidates:raise ValueError(f'No complete safe campsite in fixed scene {i}')
        x,y=min(candidates,key=lambda p:abs(p[1]-56)+.15*abs(p[0]-32))
        left,top=x-8,y-14
        crop=F.pad(background[None],(24,24,20,20),mode='replicate')[:,:,top+20:top+40,left+24:left+48]
        with torch.inference_mode():prediction,alpha=inserter.composite(background[None],crop,torch.tensor([i%4]))
        result=background.clone();active=torch.zeros((64,64),dtype=torch.bool)
        for cy in range(20):
            for cx in range(24):
                if 0<=top+cy<64 and 0<=left+cx<64:
                    result[:,top+cy,left+cx]=prediction[0,:,cy,cx];active[top+cy,left+cx]=alpha[0,0,cy,cx]
        assert not (active&~safe).any(),'Predicted campsite extends beyond safe terrain'
        assert torch.equal(result[:,water[0].bool()],background[:,water[0].bool()]),'River modified'
        assert torch.equal(result[:,~active],background[:,~active])
        def image(t):return Image.fromarray(((t.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
        bg=image(background);im=image(result);bg.save(out/f'{row+1:02d}_background.png');im.save(out/f'{row+1:02d}_campsite.png')
        draw.text((4,row*280+3),f'{sky} | snow + river / campsite inserted / detail',fill='white')
        board.paste(bg.resize((256,256),Image.Resampling.NEAREST),(0,row*280+24));board.paste(im.resize((256,256),Image.Resampling.NEAREST),(256,row*280+24))
        board.paste(im.crop((left,top,left+24,top+20)).resize((240,200),Image.Resampling.NEAREST),(520,row*280+48))
        records.append(dict(seed=seed,sky=sky,anchor=[x,y],river_pixels_unchanged=True,outside_layers_unchanged=True,predicted_pixels=int(active.sum())))
    board.save(out/'comparison.png')
    preview=Image.new('RGB',(1024,280),'#202128');pd=ImageDraw.Draw(preview)
    for i,e in enumerate(records):
        pd.text((i*256+4,4),e['sky']+' / snow + river + campsite',fill='white')
        preview.paste(Image.open(out/f'{i+1:02d}_campsite.png').resize((256,256),Image.Resampling.NEAREST),(i*256,24))
    preview.save(out/'preview.png')
    (out/'report.json').write_text(json.dumps(dict(examples=records,training_updates=0,protocol='Refined learned terrain renderer with supplied procedural rock context, river masks and neutral detail hints. Original learned campsite RGB-alpha model adds tent and fire. Placement selected by full-footprint rules on supplied semantic dry-ground masks, not the learned placement predictor. Inference only; no snow+river or snow+campsite training. Every active predicted campsite pixel checked on clear dry ground; water and outside-layer pixels preserved exactly. Not autonomous layout generation.'),indent=2))
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Snow + river + campsite</h1><p>Supplied layout rendered as snow, then learned tent-and-fire insertion. Full campsite clearance checked with semantic masks. No retraining. Background | result | detail.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    print(out/'index.html')


if __name__=='__main__':main()
