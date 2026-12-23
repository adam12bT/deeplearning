"""Frozen-model two-stage probe, not a trained inpainting/object model."""
import hashlib
import json
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig,CompositionalTransformer


@torch.inference_mode()
def refill_region(model,background,conditions,mask,top_k=50):
    if mask.dtype!=torch.bool or mask.shape!=(background.shape[1],):
        raise ValueError('Expected a one-dimensional boolean token mask')
    result=background.clone()
    for index in mask.nonzero().flatten().tolist():
        logits=model.lm_head(model._hidden(result[:,:index],conditions)[:,-1])
        cutoff=torch.topk(logits,min(top_k,logits.shape[-1])).values[:,-1:]
        probabilities=torch.softmax(logits.masked_fill(logits<cutoff,-float('inf')),dim=-1)
        result[:,index]=torch.multinomial(probabilities,1).squeeze(1)
    assert torch.equal(result[:,~mask],background[:,~mask])
    return result


def main():
    torch.set_num_threads(4)
    out=Path('runs/hierarchy_frozen_probe');out.mkdir(exist_ok=False)
    path=Path('checkpoints/model_condition_consistency/best.pt')
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    fields=checkpoint['conditions_metadata']['condition_fields'];names=checkpoint['conditions_metadata']['condition_names']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**checkpoint['config'])).to(device).eval()
    model.load_state_dict(checkpoint['model_state'])
    codec_path=Path(checkpoint['tokenizer']['checkpoint'])
    assert hashlib.sha256(codec_path.read_bytes()).hexdigest()==checkpoint['tokenizer']['checkpoint_sha256']
    codec=load_tokenizer(codec_path,device)
    scenes=[(sky,'plains',ground,'none','none') for sky in ('day','night') for ground in ('grass','snow') for _ in range(2)]
    def encode(values):return [names[f].index(v) for f,v in zip(fields,values)]
    empty=torch.tensor([encode(s) for s in scenes],device=device)
    requested=empty.clone();requested[:,4]=names['objects'].index('campsite')
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        torch.manual_seed(735601);background=model.generate(empty,temperature=1.,top_k=50)
        print('Generated eight background samples',flush=True)
        torch.manual_seed(735601);direct=model.generate(requested,temperature=1.,top_k=50)
        print('Generated eight direct campsite requests',flush=True)
        mask=torch.zeros((32,32),dtype=torch.bool,device=device)
        mask[22:31,7:26]=True
        torch.manual_seed(735602);staged=refill_region(model,background,requested,mask.flatten())
        print('Completed foreground-region resampling',flush=True)
    tensors={'background':background,'direct':direct,'staged':staged}
    pixels={}
    with torch.inference_mode():
        for tag,tokens in tensors.items():
            pixels[tag]=((codec.decode_from_indices(tokens.reshape(-1,32,32))+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
    board=Image.new('RGB',(804,8*286+36),'#202028');draw=ImageDraw.Draw(board)
    draw.text((6,8),'FROZEN HIERARCHY PROBE | background / direct request / resampled foreground',fill='white')
    for row,scene in enumerate(scenes):
        for col,tag in enumerate(tensors):
            im=Image.fromarray(pixels[tag][row]);im.save(out/f'{row+1:02d}_{tag}.png')
            x,y=col*268,36+row*286
            draw.text((x+3,y+3),f'{scene[0]} / {scene[2]} #{row%2+1} | {tag}',fill='white')
            board.paste(im.resize((256,256),Image.Resampling.NEAREST),(x,y+24))
    board.save(out/'comparison.png')
    torch.save(dict(**{k:v.cpu() for k,v in tensors.items()},region_mask=mask.cpu(),conditions=requested.cpu()),out/'tokens.pt')
    report=dict(checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),epoch=checkpoint['epoch'],
        generation_batch_seed=735601,region_sampling_seed=735602,scenes=scenes,
        region_pixels_inclusive=[14,44,51,61],outside_region_unchanged=True,
        limitations=['Existing causal model, not a trained object insertion stage.',
                     'Stage two sees only preceding tokens, not the full background.',
                     'Fixed foreground rectangle, no generated-terrain placement guarantee.',
                     'No sprites pasted, no grass donor images, no retraining.',
                     'A changed patch alone does not count as a visible campsite.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'index.html').write_text('<html><body style="background:#202028;color:white;font-family:sans-serif"><h1>Frozen two-stage hierarchy probe</h1><p>Left: generated empty background. Middle: ordinary campsite request. Right: resample only the foreground under campsite controls, preserving all other pixels. Existing causal model, not a trained insertion model. All outputs shown.</p><img style="max-width:100%;image-rendering:pixelated" src="comparison.png"></body></html>')
    print(f'Gallery: {out / "index.html"}',flush=True)


if __name__=='__main__':main()
