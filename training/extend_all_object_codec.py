"""Shared visual codebook covering every supported prop, fitted on train only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizer.pixel_patches import PixelPatchTokenizer
from training.fit_pixel_patches import assign


def main():
    torch.set_num_threads(4)
    parent=Path('checkpoints/pixel_patches_object_detail/tokenizer.pt')
    out=Path('checkpoints/pixel_patches_all_objects/tokenizer.pt')
    if out.exists():raise SystemExit('Candidate exists; refusing overwrite')
    parent_hash=hashlib.sha256(parent.read_bytes()).hexdigest()
    identity=json.loads(Path('checkpoints/tokens_consistency_candidate/tokenizer.json').read_text())
    root=Path(identity['dataset_root']);manifest_path=root/'manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()==identity['manifest_sha256']
    rows=json.loads(manifest_path.read_text());schema=json.loads((root/'schema.json').read_text())
    empty={e['matched_group']:e for e in rows if e['split']=='train' and e['objects']=='none'}
    groups=defaultdict(list)
    object_names=['trees','settlement','igloo','igloo_trees']
    for e in rows:
        if e['split']=='train' and e['objects'] in object_names:
            groups[tuple(e[f] for f in schema['condition_fields'])].append(e)
    samples={name:[] for name in object_names};selected=[]
    for number,group in enumerate(groups.values(),1):
        group=sorted(group,key=lambda e:e['filename'])
        for i in range(8):
            e=group[i*len(group)//8]
            assert not any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules'])
            with Image.open(root/e['path']) as image:a=np.asarray(image.convert('RGB')).copy()
            with Image.open(root/empty[e['matched_group']]['path']) as image:b=np.asarray(image.convert('RGB')).copy()
            edit=torch.from_numpy((a!=b).any(2)).reshape(32,2,32,2).any(3).any(1)
            region=F.max_pool2d(edit.float()[None,None],3,1,1)[0,0].bool()
            tensor=torch.from_numpy(a).permute(2,0,1).float()/127.5-1
            samples[e['objects']].append((PixelPatchTokenizer.patches(tensor[None])[0][region]*255).round().byte())
            selected.append(e['filename'])
        if number%50==0:print(f'Collected detail groups {number}/{len(groups)}',flush=True)
    old=torch.load(parent,map_location='cpu',weights_only=True)['codebook']
    book=old.clone();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    counts_by_object={}
    for name in object_names:
        raw,counts=torch.unique(torch.cat(samples[name]),dim=0,return_counts=True)
        keys={row.numpy().tobytes() for row in (book*255).round().byte()}
        keep=torch.tensor([row.numpy().tobytes() not in keys for row in raw])
        raw=raw[keep];counts=counts[keep]
        points=raw.float().to(device)/255
        if not len(points):counts_by_object[name]=0;continue
        _,errors=assign(points,book.to(device));frequency=counts.float().to(device).sqrt()
        additions=[]
        for step in range(min(512,len(points))):
            index=int((errors*frequency).argmax())
            if float(errors[index])<1e-10:break
            additions.append(index)
            errors=torch.minimum(errors,(points-points[index]).square().sum(1));errors[index]=0
        book=torch.cat([book,points[additions].cpu()]);counts_by_object[name]=len(additions)
        print(f'{name}: appended {len(additions)} actual training patches; vocab {len(book)}',flush=True)
    assert torch.equal(book[:len(old)],old)
    fit=dict(parent_checkpoint=str(parent),parent_sha256=parent_hash,retained_tokens=len(old),
        added_by_object=counts_by_object,training_filenames=selected,manifest_sha256=identity['manifest_sha256'],
        covered_objects=['campsite',*object_names],validation_used=False,test_used=False,snow_campsite_used=False,
        note='Campsite detail retained from training-only parent; up to 512 extra real patches per other object label. Shared whole-image tokenizer, not separate tokenizers.')
    out.parent.mkdir(exist_ok=False)
    torch.save(dict(model_type='pixel_patch_v1',codebook=book,
        config=dict(num_embeddings=len(book),patch_size=2,in_channels=3),fit=fit),out)
    (out.parent/'fit.json').write_text(json.dumps(fit,indent=2))
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==parent_hash
    print(f'Saved all-object codec with {len(book)} tokens',flush=True)


if __name__=='__main__':main()
