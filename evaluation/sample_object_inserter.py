"""Evaluate familiar insertion first, then genuine generated snow backgrounds."""
import json
import argparse
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.object_inserter import ObjectInserter
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from training.train_object_inserter import InsertionPairs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',default='checkpoints/object_insertion_pilot/best.pt')
    parser.add_argument('--tokens-dir',default='checkpoints/tokens_consistency_candidate')
    parser.add_argument('--out',default='runs/object_insertion_pilot/samples')
    parser.add_argument('--all-objects',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    out=Path(args.out);out.mkdir(exist_ok=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    editor=ObjectInserter(checkpoint['model_state']['codebook']).to(device).eval()
    editor.load_state_dict(checkpoint['model_state'])
    codec=load_tokenizer(Path(checkpoint['tokenizer']['checkpoint']),device)
    data=InsertionPairs(Path(args.tokens_dir),'val')
    metadata=json.loads((Path(args.tokens_dir)/'condition_names.json').read_text())
    object_names=metadata['condition_names']['objects']
    rows=[]
    # Familiar cases check that the editor can insert known objects at all.
    for object_id in (range(1,6) if args.all_objects else (3,4)):
        choices=[i for i,(_,target) in enumerate(data.pairs) if int(data.objects[target])==object_id]
        selected=(choices[0],choices[len(choices)//2])
        if args.all_objects:
            selected=[]
            for sky in ('day','night'):
                sky_id=metadata['condition_names']['sky'].index(sky)
                pool=[i for i in choices if int(data.conditions[data.pairs[i][1],0])==sky_id]
                selected.append(pool[0])
        for index in selected:
            bg,target,obj,mask,_=data[index]
            with torch.inference_mode():pred,edit=editor.insert(bg[None].to(device),obj[None].to(device),mask[None].to(device))
            rows.append((f'familiar validation | {object_names[int(obj)]}',bg,target,pred[0].cpu(),mask))
    parent=torch.load('checkpoints/model_condition_consistency/best.pt',map_location='cpu',weights_only=True)
    generator=CompositionalTransformer(CompositionalConfig(**parent['config'])).to(device).eval()
    generator.load_state_dict(parent['model_state'])
    # Frozen generator retains its old visual IDs. Append-only codec must
    # decode those IDs identically before passing the background to the editor.
    old_codec=load_tokenizer(Path(parent['tokenizer']['checkpoint']),device)
    if not torch.equal(codec.codebook[:len(old_codec.codebook)],old_codec.codebook):
        raise ValueError('Frozen background generator visual IDs changed')
    fields=parent['conditions_metadata']['condition_fields'];names=parent['conditions_metadata']['condition_names']
    scenes=[(sky,'plains',ground,'none','none') for sky in ('day','night') for ground in ('grass','snow')]
    conditions=torch.tensor([[names[f].index(v) for f,v in zip(fields,s)] for s in scenes],device=device)
    torch.manual_seed(735702)
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        backgrounds=generator.generate(conditions).reshape(-1,32,32)
    mask=torch.zeros_like(backgrounds,dtype=torch.bool);mask[:,22:31,7:26]=True
    with torch.inference_mode():predictions,edits=editor.insert(backgrounds,torch.full((4,),3,device=device),mask)
    for i,s in enumerate(scenes):
        rows.append((f'generated {s[0]} / {s[2]} + campsite',backgrounds[i].cpu(),None,predictions[i].cpu(),mask[i].cpu()))
    board=Image.new('RGB',(804,len(rows)*286+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((5,8),'SEPARATELY TRAINED INSERTER | empty background / familiar target or blank / inserted output',fill='white')
    report=dict(editor_epoch=checkpoint['epoch'],examples=[],limitation='Fixed generated-scene rectangles are not a terrain segmentation system. Familiar target masks are target-derived bounding rectangles. No sprite pasting. Snow+campsite excluded from training.')
    for row,(label,bg,target,pred,region) in enumerate(rows):
        assert torch.equal(bg[~region],pred[~region])
        for col,(tag,tokens) in enumerate((('background',bg),('reference',target),('inserted',pred))):
            x,y=col*268,36+row*286;draw.text((x+2,y+2),label,fill='white')
            draw.text((x+2,y+15),tag if tokens is not None else 'no target for unseen request',fill='white')
            if tokens is None:continue
            with torch.inference_mode():pixels=((codec.decode_from_indices(tokens[None].to(device))+1)*127.5).clamp(0,255).round().byte()[0].permute(1,2,0).cpu().numpy()
            im=Image.fromarray(pixels);im.save(out/f'{row+1:02d}_{tag}.png')
            board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+28))
        report['examples'].append(dict(label=label,changed_tokens=int((pred!=bg).sum()),outside_mask_unchanged=True))
    board.save(out/'comparison.png');(out/'report.json').write_text(json.dumps(report,indent=2))
    familiar_count=len(rows)-4
    (out/'index.html').write_text(f'<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Trained object insertion pilot</h1><p>First {familiar_count} rows: familiar validation pairs with references. Last four: model-generated backgrounds with a campsite request, including unseen snow+campsite. All outputs shown.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery ready: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
