"""Matched default/label-strengthening sampling trial; weights are never changed."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from tokenizer.checkpoints import load_tokenizer
from transformer.compositional import CompositionalConfig,CompositionalTransformer


@torch.inference_mode()
def steer(model,conditions,ground_alternative,object_alternative,scale=1.,seed=731501):
    torch.manual_seed(seed)
    count=len(conditions);tokens=torch.empty(count,0,dtype=torch.long,device=conditions.device)
    controls=torch.cat([conditions,ground_alternative,object_alternative])
    for _ in range(model.cfg.block_size):
        context=torch.cat([tokens,tokens,tokens])
        positive,ground,objects=model.lm_head(model._hidden(context,controls)[:,-1]).split(count)
        logits=positive+scale*(positive-ground)+scale*(positive-objects)
        cutoff=logits.topk(50).values[:,-1:]
        logits=logits.masked_fill(logits<cutoff,-float('inf'))
        sample=torch.multinomial(F.softmax(logits,dim=-1),1)
        tokens=torch.cat([tokens,sample],1)
    return tokens


def main():
    torch.set_num_threads(4)
    out=Path('runs/composition_steering_trial');out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise SystemExit('Trial already exists')
    path=Path('checkpoints/model_expanded_large/best.pt');digest=hashlib.sha256(path.read_bytes()).hexdigest()
    cp=torch.load(path,map_location='cpu',weights_only=True);meta=cp['conditions_metadata'];names=meta['condition_names'];fields=meta['condition_fields']
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CompositionalTransformer(CompositionalConfig(**cp['config'])).to(device).eval();model.load_state_dict(cp['model_state'])
    labels=dict(sky='night',landform='mountains',ground='snow',water='frozen_lake',objects='igloo_trees')
    conditions=torch.tensor([[names[f].index(labels[f]) for f in fields]]*4,device=device)
    negative_ground=conditions.clone();negative_ground[:,2]=names['ground'].index('rock')
    negative_objects=conditions.clone();negative_objects[:,4]=names['objects'].index('none')
    seed=731501;generated={}
    for tag,scale in [('default',0),('label_strength_0.5',.5),('label_strength_1',1.)]:
        torch.manual_seed(seed)
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            tokens=model.generate(conditions,temperature=1,top_k=50) if not scale else steer(model,conditions,negative_ground,negative_objects,scale,seed)
        generated[tag]=tokens
        print('Generated:',tag,flush=True)
    codec=load_tokenizer(Path(cp['tokenizer']['checkpoint']),device)
    sheet=Image.new('RGB',(1040,len(generated)*286+26),'#202028');d=ImageDraw.Draw(sheet)
    d.text((5,4),'night / mountains / snow / frozen lake / igloo + trees | same weights and seed',fill='white')
    for row,(tag,tokens) in enumerate(generated.items()):
        with torch.inference_mode():pixels=((codec.decode_from_indices(tokens.reshape(-1,32,32))+1)*127.5).clamp(0,255).round().byte().permute(0,2,3,1).cpu().numpy()
        d.text((5,29+row*286),tag,fill='white')
        for i,array in enumerate(pixels):
            im=Image.fromarray(array);im.save(out/f'{tag}_{i}.png')
            sheet.paste(im.resize((256,256),Image.Resampling.NEAREST),(i*260,50+row*286))
    sheet.save(out/'comparison.png')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    (out/'report.json').write_text(json.dumps(dict(checkpoint_sha256=digest,features=labels,seed=seed,
        scales=[0,.5,1],method='logits = desired + scale*(desired-rock) + scale*(desired-no_objects); other labels fixed',
        limitation='Heuristic development trial; alternative control combinations may themselves be unseen. No retraining or promotion.'),indent=2))


if __name__=='__main__':main()
