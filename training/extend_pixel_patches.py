"""Append training-derived prototypes without changing any existing token meaning."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import torch
from datasets.compositional_dataset import CompositionalDataset
from tokenizer.checkpoints import load_tokenizer
from tokenizer.pixel_patches import PixelPatchTokenizer
from training.fit_pixel_patches import assign


def main():
    torch.set_num_threads(4);torch.manual_seed(731301)
    out=Path('checkpoints/pixel_patches_expanded/tokenizer.pt')
    if out.exists():raise SystemExit('Refusing overwrite')
    parent=Path('checkpoints/pixel_patches_candidate/tokenizer.pt')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    codec=load_tokenizer(parent,device)
    data=CompositionalDataset('dataset_snow_candidate/manifest.json','dataset_snow_candidate','train')
    schema=json.loads(Path('dataset_snow_candidate/schema.json').read_text())
    groups=defaultdict(list)
    for i,e in enumerate(data.entries):
        if e['ground']=='snow' or e['objects']=='campsite':groups[tuple(e[f] for f in data.condition_fields)].append(i)
    generator=torch.Generator().manual_seed(731301);samples=[];selected=[]
    for ids in groups.values():
        for i in torch.randperm(len(ids),generator=generator)[:6].tolist():
            index=ids[i];e=data.entries[index]
            assert not any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules'])
            selected.append(e['filename']);image,_=data[index]
            patches=PixelPatchTokenizer.patches(image[None]).reshape(-1,12)
            patches=(patches*255).round()/255
            edge=((patches.reshape(-1,3,4).amax(2)-patches.reshape(-1,3,4).amin(2)).sum(1)>.035).nonzero().flatten()
            uniform=patches[torch.randperm(len(patches),generator=generator)[:32]]
            detail=patches[edge[torch.randint(len(edge),(32,),generator=generator)]] if len(edge) else uniform
            samples.append(torch.cat([uniform,detail]))
    raw=torch.unique(torch.cat(samples),dim=0);points=raw.to(device);old=codec.codebook
    _,errors=assign(points,old)
    hard=points[errors.topk(min(32768,len(errors))).indices]
    solids=(raw.reshape(-1,3,4).amax(2)==raw.reshape(-1,3,4).amin(2)).all(1)
    solid_rows=raw[solids].to(device);_,solid_error=assign(solid_rows,old)
    fixed=solid_rows[solid_error>1e-7]
    count=1024
    if len(fixed)>=count:raise RuntimeError('Too many uncovered solid colors')
    extra=torch.cat([fixed,hard[torch.randperm(len(hard),device=device)[:count-len(fixed)]]])
    with torch.inference_mode():
        for iteration in range(12):
            labels,errors=assign(points,torch.cat([old,extra]));new=labels>=len(old)
            sums=torch.zeros_like(extra);sums.index_add_(0,labels[new]-len(old),points[new])
            sizes=torch.bincount(labels[new]-len(old),minlength=count)
            extra=sums/sizes.clamp_min(1)[:,None]
            empty=sizes==0
            if empty.any():extra[empty]=points[errors.topk(int(empty.sum())).indices]
            extra[:len(fixed)]=fixed
            if iteration%3==2:print('Extension fit',iteration+1,'/12',float(errors.mean()),flush=True)
        nearest,_=assign(extra,points,chunk_size=64)
        keys={row.numpy().tobytes() for row in (old.cpu()*255).round().byte()}
        additions=[]
        for row in raw[nearest.cpu()]:
            key=(row*255).round().byte().numpy().tobytes()
            if key not in keys:keys.add(key);additions.append(row)
        _,errors=assign(points,torch.cat([old,torch.stack(additions).to(device)]))
        for i in errors.argsort(descending=True).cpu().tolist():
            if len(additions)==count:break
            row=raw[i];key=(row*255).round().byte().numpy().tobytes()
            if key not in keys:keys.add(key);additions.append(row)
    book=torch.cat([old.cpu(),torch.stack(additions)])
    assert len(book)==3072 and torch.equal(book[:len(old)],old.cpu())
    out.parent.mkdir(parents=True)
    torch.save(dict(model_type='pixel_patch_v1',codebook=book,config=dict(num_embeddings=len(book),patch_size=2,in_channels=3),
        fit=dict(parent_checkpoint=str(parent),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                 retained_tokens=len(old),added_tokens=count,seed=731301,training_filenames=selected,
                 heldout_used=False,validation_used=False,
                 manifest_sha256=hashlib.sha256(Path('dataset_snow_candidate/manifest.json').read_bytes()).hexdigest())),out)
    print('Saved append-only codec:',out,flush=True)


if __name__=='__main__':main()
