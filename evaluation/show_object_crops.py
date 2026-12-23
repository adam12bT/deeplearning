"""Compose independently predicted object layers back onto full validation scenes."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from evaluation.fit_object_crops import collect,CropRGBA,assess


def main():
    torch.set_num_threads(4)
    run=Path('runs/object_crops_rgba');out=run/'full_scenes';out.mkdir(exist_ok=False)
    batch,metadata=collect('val')
    checkpoint=torch.load('checkpoints/object_crops_rgba/best.pt',map_location='cpu',weights_only=True)
    model=CropRGBA().eval();model.load_state_dict(checkpoint['model_state'])
    prediction,_,_=assess(model,batch)
    groups={}
    for i,m in enumerate(metadata):groups.setdefault(m['path'],[]).append(i)
    rows=[]
    for path,ids in groups.items():
        bg=batch[0][ids[0]].clone();output=bg.clone()
        with Image.open(Path('dataset_consistency_candidate')/path) as im:target=im.convert('RGB').copy()
        for i in ids:
            m=metadata[i];left,top=m['left'],m['top'];changed=(prediction[i]!=batch[1][i]).any(0)
            for cy,cx in changed.nonzero().tolist():
                if 0<=top+cy<64 and 0<=left+cx<64:output[:,top+cy,left+cx]=prediction[i,:,cy,cx]
        def image(t):return Image.fromarray(((t.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
        rows.append((metadata[ids[0]],image(bg),target,image(output)))
    # Fixed first scene per source/lighting, no selection by image quality.
    shown=[]
    for source in ('trees','settlement','campsite','igloo','igloo_trees'):
        for sky in ('day','night'):
            row=next((r for r in rows if r[0]['source']==source and r[0]['sky']==sky),None)
            if row:shown.append(row)
    board=Image.new('RGB',(768,len(shown)*280),'#202128');draw=ImageDraw.Draw(board)
    for i,(m,bg,target,pred) in enumerate(shown):
        draw.text((5,i*280+3),f'{m["source"]} / {m["sky"]} / {m["ground"]} | background / target / prediction',fill='white')
        for col,im in enumerate((bg,target,pred)):board.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,i*280+24))
    board.save(out/'overview.png')
    html=['<html><body style="background:#202128;color:white;font-family:Arial"><h1>Full validation scenes</h1><p>Background | original target | predicted object layers. Positions and sizes are reference-derived. Background is copied unchanged outside predicted layers. No autonomous placement or unseen-combination claim.</p><img src="overview.png" style="max-width:100%;image-rendering:pixelated"><h2>All 80 fixed validation scenes</h2>']
    for i,(m,bg,target,pred) in enumerate(rows):
        sheet=Image.new('RGB',(768,280),'#202128');d=ImageDraw.Draw(sheet)
        d.text((5,3),f'{i+1}: {m["source"]} / {m["sky"]} / {m["ground"]}',fill='white')
        for col,im in enumerate((bg,target,pred)):sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,24))
        sheet.save(out/f'{i+1:03d}.png');html.append(f'<img src="{i+1:03d}.png" style="max-width:100%;image-rendering:pixelated"><br>')
    (out/'index.html').write_text(''.join(html)+'</body></html>')
    print(out/'index.html')


if __name__=='__main__':main()
