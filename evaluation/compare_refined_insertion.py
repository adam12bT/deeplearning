"""Same-background comparison isolates tighter masks from editor fine-tuning."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.object_inserter import ObjectInserter


def main():
    torch.set_num_threads(4)
    out=Path('runs/object_insertion_refined/samples');out.mkdir(exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[Path('checkpoints/object_insertion_pilot/best.pt'),Path('checkpoints/object_insertion_refined/best.pt')]
    bundles=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    assert bundles[0]['tokenizer']==bundles[1]['tokenizer']
    identity=bundles[0]['tokenizer'];codec_path=Path(identity['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    codec=load_tokenizer(codec_path,device)
    editors=[]
    for bundle in bundles:
        editor=ObjectInserter(bundle['model_state']['codebook']).to(device).eval()
        editor.load_state_dict(bundle['model_state']);editors.append(editor)
    board=Image.new('RGB',(1072,4*292+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((5,8),'SAME BACKGROUND | old model/wide mask | old model/tight mask | refined model/tight mask',fill='white')
    report=dict(models=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),epoch=b['epoch']) for p,b in zip(paths,bundles)],examples=[])
    labels=['day / grass','day / snow','night / grass','night / snow']
    for row,label in enumerate(labels):
        source=Path(f'runs/object_insertion_pilot/samples/{row+5:02d}_background.png')
        with Image.open(source) as im:raw=np.asarray(im.convert('RGB')).copy()
        x=torch.from_numpy(raw).permute(2,0,1).unsqueeze(0).float().to(device)/127.5-1
        with torch.inference_mode():bg=codec.encode_to_indices(x)
        wide=torch.zeros_like(bg,dtype=torch.bool);wide[:,22:31,7:26]=True
        tight=torch.zeros_like(bg,dtype=torch.bool);tight[:,21:31,10:22]=True
        obj=torch.tensor([3],device=device)
        with torch.inference_mode():
            old_wide,_=editors[0].insert(bg,obj,wide)
            old_tight,_=editors[0].insert(bg,obj,tight)
            new_tight,_=editors[1].insert(bg,obj,tight)
        pictures=[('background',bg),('old_wide',old_wide),('old_tight',old_tight),('refined_tight',new_tight)]
        for col,(tag,tokens) in enumerate(pictures):
            with torch.inference_mode():pixels=((codec.decode_from_indices(tokens)+1)*127.5).clamp(0,255).round().byte()[0].permute(1,2,0).cpu().numpy()
            image=Image.fromarray(pixels);image.save(out/f'{row+1:02d}_{tag}.png')
            xx,yy=col*268,36+row*292
            draw.text((xx+3,yy+2),label,fill='white');draw.text((xx+3,yy+17),tag,fill='white')
            board.paste(image.resize((256,256),Image.Resampling.NEAREST),(xx,yy+32))
        assert torch.equal(bg[~tight],new_tight[~tight])
        report['examples'].append(dict(label=label,background=str(source),outside_mask_unchanged=True,
            old_wide_changed=int((old_wide!=bg).sum()),old_tight_changed=int((old_tight!=bg).sum()),refined_changed=int((new_tight!=bg).sum())))
    board.save(out/'comparison.png');(out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Refining one-campsite insertion</h1><p>Identical saved backgrounds in every column. Compare old/wide, old/tight, and refined/tight to separate mask effects from fine-tuning. Snow+campsite remains excluded. A tighter mask does not guarantee one complete campsite.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery ready: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
