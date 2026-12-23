"""Fixed end-to-end inference: AR background, learned ground, learned object layer."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig,CompositionalTransformer
from transformer.anchored_rgba import AnchoredRGBA
from evaluation.placement_pilot import GroundPredictor
from evaluation.refine_igloo_details import DetailedIgloo


def select(probability,kind):
    # Fixed known object footprints, not ground-truth scene segmentation.
    l,r,t,b=(6,13,13,3) if kind=='campsite' else (10,12,12,1)
    safety=1-F.max_pool2d(F.pad(1-probability,(l,r,t,b),value=1),(t+b+1,l+r+1),1)
    yy,xx=torch.meshgrid(torch.arange(64),torch.arange(64),indexing='ij')
    tie=1e-5*(1-((xx-31.5).square()+(yy-52).square())/8192)
    index=int((safety[0,0]+tie).flatten().argmax());y,x=divmod(index,64)
    return x,y,float(safety[0,0,y,x])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preset',choices=['mixed','river_igloo'],default='mixed');parser.add_argument('--seed',type=int,default=747001);parser.add_argument('--out',default='runs/complete_pipeline_v1');args=parser.parse_args()
    torch.set_num_threads(4);seed=args.seed;torch.manual_seed(seed)
    run=Path(args.out);run.mkdir(exist_ok=False)
    def status(**kw):(run/'status.json').write_text(json.dumps(kw,indent=2))
    paths=dict(background='checkpoints/model_condition_consistency/best.pt',placement='checkpoints/placement_pilot/model.pt',
               campsite='checkpoints/anchored_rgba_pilot/model.pt',igloo='checkpoints/igloo_detail_refinement/best.pt')
    hashes={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in paths.items()}
    scenarios=[]
    for sky in ('day','night'):
        options=[('grass','river','campsite'),('snow','frozen_lake','campsite'),('sand','lake','igloo'),('rock','none','igloo')] if args.preset=='mixed' else [(g,'river','igloo') for g in ('grass','sand','rock','snow')]
        for ground,water,obj in options:
            scenarios.append(dict(sky=sky,landform='mountains',ground=ground,water=water,objects='none',requested_object=obj))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent=torch.load(paths['background'],map_location='cpu',weights_only=True)
    generator=CompositionalTransformer(CompositionalConfig(**parent['config'])).to(device).eval();generator.load_state_dict(parent['model_state'])
    codec=load_tokenizer(Path(parent['tokenizer']['checkpoint']),device)
    fields=parent['conditions_metadata']['condition_fields'];names=parent['conditions_metadata']['condition_names']
    conditions=torch.tensor([[names[f].index(s[f]) for f in fields] for s in scenarios],device=device)
    status(status='generating_backgrounds',images=8,seed=seed)
    generated=torch.empty((8,0),dtype=torch.long,device=device)
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
        for step in range(generator.cfg.block_size):
            logits=generator.lm_head(generator._hidden(generated,conditions)[:,-1])
            cutoff=torch.topk(logits,50).values[:,-1:]
            logits=logits.masked_fill(logits<cutoff,-float('inf'))
            token=torch.multinomial(F.softmax(logits,dim=-1),1);generated=torch.cat((generated,token),1)
            if (step+1)%128==0:
                print(f'Background tokens {step+1}/1024, batch 8',flush=True);status(status='generating_backgrounds',token=step+1,total_tokens=1024)
        backgrounds=codec.decode_from_indices(generated.reshape(-1,32,32)).float().cpu()
    del generator,codec
    ground=GroundPredictor().eval();ground.load_state_dict(torch.load(paths['placement'],map_location='cpu',weights_only=True)['model_state'])
    camp=AnchoredRGBA().eval();camp.load_state_dict(torch.load(paths['campsite'],map_location='cpu',weights_only=True)['model_state'])
    igloo=DetailedIgloo().eval();igloo.load_state_dict(torch.load(paths['igloo'],map_location='cpu',weights_only=True)['model_state'])
    board=Image.new('RGB',(1024,8*300),'#202128');draw=ImageDraw.Draw(board);records=[]
    for i,scene in enumerate(scenarios):
        bg=backgrounds[i:i+1]
        with torch.inference_mode():probability=ground(bg).sigmoid()
        x,y,confidence=select(probability,scene['requested_object']);sky_id=names['sky'].index(scene['sky'])
        if scene['requested_object']=='campsite':
            left,top,w,h=x-8,y-14,24,20
        else:left,top,w,h=x-16,y-24,32,24
        crop=F.pad(bg,(32,32,24,24),mode='replicate')[:,:,top+24:top+24+h,left+32:left+32+w]
        with torch.inference_mode():
            if scene['requested_object']=='campsite':prediction,alpha=camp.composite(bg,crop,torch.tensor([sky_id]))
            else:
                prediction,body,shadow=igloo.insert(crop,torch.tensor([sky_id]));alpha=body|shadow
        output=bg[0].clone();active=torch.zeros((64,64),dtype=torch.bool)
        for cy in range(h):
            for cx in range(w):
                if 0<=top+cy<64 and 0<=left+cx<64:
                    output[:,top+cy,left+cx]=prediction[0,:,cy,cx];active[top+cy,left+cx]=alpha[0,0,cy,cx]
        assert torch.equal(output[:,~active],bg[0,:,~active])
        accepted=confidence>=.9
        def image(t):return Image.fromarray(((t.permute(1,2,0).clamp(-1,1).numpy()+1)*127.5).round().astype('uint8'))
        empty=image(bg[0]);result=image(output);accepted_im=result if accepted else empty
        empty.save(run/f'{i+1:02d}_background.png');result.save(run/f'{i+1:02d}_raw_prediction.png');accepted_im.save(run/f'{i+1:02d}_gated_output.png')
        heat=Image.fromarray((probability[0,0].numpy()*255).round().astype('uint8')).convert('RGB')
        ImageDraw.Draw(heat).rectangle((x-3,y-3,x+3,y+3),outline='lime' if accepted else 'red')
        title=f'{i+1}: {scene["sky"]}/{scene["ground"]}/{scene["water"]} + {scene["requested_object"]} | confidence {confidence:.3f} | '+('ACCEPTED' if accepted else 'LOW CONFIDENCE: output withheld')
        draw.text((4,i*300+3),title,fill='white')
        for col,(tag,im) in enumerate((('AR background',empty),('Predicted ground + anchor',heat),('Raw insertion (diagnostic)',result),('Confidence-gated output',accepted_im))):
            draw.text((col*256+3,i*300+20),tag,fill='white');board.paste(im.resize((256,256),Image.Resampling.NEAREST),(col*256,i*300+44))
        records.append(dict(**scene,anchor=[x,y],placement_score=confidence,accepted=accepted,changed_pixels=int(active.sum()),outside_layers_unchanged=True,
                            actual_safety='unscored: AR background has no ground-truth segmentation'))
    board.save(run/'comparison.png')
    report=dict(preset=args.preset,seed=seed,temperature=1.,top_k=50,models=paths,sha256=hashes,examples=records,
        protocol='End-to-end inference only. Eight fixed AR-generated empty backgrounds; image-only ground predictor and deterministic object-footprint scoring choose anchors. No renderer masks, manual anchors, target silhouettes, or source sprites at inference. Low-confidence raw predictions are shown for diagnosis but withheld in gated outputs. Score threshold .9 is a heuristic, not calibrated safety. Requested features/object quality require visual review. Shape/detail inserters are fixed-design specialists, not unconstrained object generators. No retraining; snow placement known weak.')
    (run/'report.json').write_text(json.dumps(report,indent=2))
    (run/'index.html').write_text('<html><body style="background:#202128;color:white;font-family:Arial"><h1>Complete pipeline: fixed eight-scene test</h1><p>AR background | predicted ground and chosen anchor | raw insertion | confidence-gated output. All cases shown. Low-confidence insertions are diagnostic only; final output retains the background. Ground truth is unavailable for generated scenery, so scores do not prove safe placement. No retraining.</p><img src="comparison.png" style="max-width:100%;image-rendering:pixelated"></body></html>')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==hashes[k] for k,p in paths.items())
    status(status='completed',accepted=sum(r['accepted'] for r in records),total=8,gallery=str(run/'index.html'))
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
