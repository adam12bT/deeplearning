"""First test is familiar RGB reconstruction/inpainting, without teacher forcing."""
import json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from training.train_diffusion_inserter import RGBCampsitePairs
from transformer.diffusion_inserter import DiffusionInserter


def main():
    torch.set_num_threads(4)
    out=Path('runs/diffusion_insertion_pilot/familiar_samples');out.mkdir(exist_ok=False)
    checkpoint=torch.load('checkpoints/diffusion_insertion_pilot/best.pt',map_location='cpu',weights_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=DiffusionInserter(**checkpoint['config']).to(device).eval();model.load_state_dict(checkpoint['model_state'])
    data=RGBCampsitePairs('val')
    ids=[i*len(data)//6 for i in range(6)]
    examples=[data[i] for i in ids]
    bg,target,mask,edit,obj=[torch.stack([e[j] for e in examples]).to(device) for j in range(5)]
    predictions=[model.sample(bg,mask,obj,seed=seed) for seed in (737201,737202)]
    board=Image.new('RGB',(1072,6*286+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((5,8),'RGB DIFFUSION PILOT | background / original RGB target / noise seed 1 / noise seed 2',fill='white')
    report=dict(epoch=checkpoint['epoch'],sampling_steps=model.steps,seeds=[737201,737202],examples=[],
        note='Familiar validation backgrounds only. Pure random noise inside the target-derived bounding rectangle; true object pixels never supplied during sampling. No tokenizer, sprite pasting, best-of-seed filtering or snow-transfer claim.')
    for col,(tag,images) in enumerate([('background',bg),('reference',target),('seed1',predictions[0]),('seed2',predictions[1])]):
        pixels=((images+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
        for row,p in enumerate(pixels):
            im=Image.fromarray(p);im.save(out/f'{row+1:02d}_{tag}.png')
            e=data.entries[ids[row]]
            x,y=col*268,36+row*286
            draw.text((x+3,y+2),f'{e["sky"]}/{e["ground"]} | {tag}',fill='white')
            board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
    for i,index in enumerate(ids):
        assert all(torch.equal(pred[i].masked_select(~mask[i,None]),bg[i].masked_select(~mask[i,None])) for pred in predictions)
        report['examples'].append(dict(filename=data.entries[index]['filename'],validation_index=index,outside_mask_unchanged=True))
    board.save(out/'comparison.png');(out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>RGB diffusion inpainting: familiar scenes</h1><p>Left: empty background. Next: original RGB target. Right: two independent noise seeds. The object is generated through 100 denoising steps; no tokenizer or original object pixels are used during sampling. All outputs shown.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery ready: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
