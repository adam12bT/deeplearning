"""Inference-only unseen snow transfer with the frozen sixteen-example RGB model."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from datasets.build_snow_candidate import render_snow
from transformer.anchored_rgba import AnchoredRGBA


def main():
    torch.set_num_threads(4)
    out = Path('runs/anchored_rgba_snow'); out.mkdir(exist_ok=False)
    path = Path('checkpoints/anchored_rgba_pilot/model.pt')
    identity = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = AnchoredRGBA(**checkpoint['config']).eval()
    model.load_state_dict(checkpoint['model_state'])
    rows = []; metadata = []
    for sky_id, sky in enumerate(('dawn', 'day', 'night', 'sunset')):
        for land in ('plains', 'mountains'):
            seed = 739101 + len(rows)
            im = render_snow(dict(sky=sky, landform=land, ground='snow', water='none', objects='none'), seed)
            ground = np.asarray(im.info['ground_mask']) > 0
            water = np.asarray(im.info['water_mask']) > 0
            candidates = [(x,y) for y in range(55,61) for x in range(12,48)
                          if (ground & ~water)[y-12:y+3,x-5:x+13].all()]
            if not candidates: raise ValueError('No safe campsite footprint')
            x,y = candidates[len(candidates)//2]
            rows.append((f'{sky} / snow / {land}',im,(x,y),sky_id,'procedural snowy background'))
            metadata.append(dict(sky=sky, landform=land, seed=seed, anchor=[x,y], placement='Full source campsite footprint checked against renderer ground/water masks'))
    # The same existing AR-generated snow backgrounds used in earlier insertion tests.
    for filename, sky_id in [('06_background.png',1),('08_background.png',2)]:
        source=Path('runs/object_insertion_pilot/samples')/filename
        with Image.open(source) as im: im=im.convert('RGB').copy()
        rows.append((f'{("day" if sky_id==1 else "night")} / generated snow',im,(28,57),sky_id,str(source)))
        metadata.append(dict(source=str(source),anchor=[28,57],placement='Fixed lower-foreground anchor; no semantic ground mask available for AR output'))
    board=Image.new('RGB',(768,len(rows)*280),'#202128'); draw=ImageDraw.Draw(board)
    for i,(label,im,(x,y),sky_id,source) in enumerate(rows):
        bg=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/127.5-1
        crop=F.pad(bg[None],(24,24,20,20),mode='replicate')[:,:,y-14+20:y+6+20,x-8+24:x+16+24]
        with torch.inference_mode(): pred,alpha=model.composite(bg[None],crop,torch.tensor([sky_id]))
        result=bg.clone(); mask=torch.zeros((64,64),dtype=torch.bool)
        for cy in range(20):
            for cx in range(24):
                if 0<=y-14+cy<64 and 0<=x-8+cx<64:
                    result[:,y-14+cy,x-8+cx]=pred[0,:,cy,cx]
                    mask[y-14+cy,x-8+cx]=alpha[0,0,cy,cx]
        assert torch.equal(result[:,~mask],bg[:,~mask])
        output=Image.fromarray(((result.permute(1,2,0).numpy().clip(-1,1)+1)*127.5).round().astype('uint8'))
        im.save(out/f'{i+1:02d}_background.png');output.save(out/f'{i+1:02d}_inserted.png')
        draw.text((5,i*280+3),label+' | background / learned campsite / detail',fill='white')
        for col,image in enumerate((im,output)):
            board.paste(image.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
        detail=output.crop((x-8,y-14,x+16,y+6)).resize((240,200),Image.Resampling.NEAREST)
        board.paste(detail,(520,i*280+40))
        metadata[i].update(predicted_alpha_pixels=int(mask.sum()),outside_predicted_alpha_unchanged=True)
    board.save(out/'comparison.png')
    board.crop((0,4*280,768,6*280)).save(out/'night_preview.png')
    report=dict(checkpoint=str(path),sha256=identity,examples=metadata,
        protocol='Inference only; no parameter updates or snow+campsite training. Learned RGB and binary effect-alpha at an explicitly supplied fire anchor. No reference sprite or ground-truth object mask used for predictions. First eight backgrounds are procedural, last two are existing autoregressive outputs. Model is deterministic: examples vary background, not sampling noise. This narrow fixed-style placement task does not establish unrestricted compositional generalization.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Unseen snow + campsite</h1><p>Frozen 16-example model. Background | prediction | enlarged detail. Eight procedural snowy scenes, followed by two existing AR-generated backgrounds. Explicit anchor supplied; no retraining or source sprite insertion.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==identity
    print(out/'index.html')


if __name__=='__main__': main()
