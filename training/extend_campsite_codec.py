"""Append actual training-only detail patches; freeze existing token meanings."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F
from tokenizer.pixel_patches import PixelPatchTokenizer
from training.fit_pixel_patches import assign


def main():
    torch.set_num_threads(4);torch.manual_seed(736701)
    out=Path('checkpoints/pixel_patches_object_detail/tokenizer.pt')
    if out.exists():raise SystemExit('Candidate already exists; refusing overwrite')
    identity=json.loads(Path('checkpoints/tokens_consistency_candidate/tokenizer.json').read_text())
    parent=Path(identity['checkpoint']);root=Path(identity['dataset_root'])
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()==identity['manifest_sha256']
    manifest=json.loads((root/'manifest.json').read_text());schema=json.loads((root/'schema.json').read_text())
    empty={e['matched_group']:e for e in manifest if e['split']=='train' and e['objects']=='none'}
    groups=defaultdict(list)
    for e in manifest:
        if e['split']=='train' and e['objects']=='campsite':groups[tuple(e[f] for f in schema['condition_fields'])].append(e)
    samples=[];filenames=[]
    for group in groups.values():
        group=sorted(group,key=lambda e:e['filename'])
        for index in [i*len(group)//8 for i in range(8)]:
            e=group[index]
            assert not any(all(e[k]==v for k,v in rule.items()) for rule in schema['heldout_rules'])
            assert e['ground']!='snow'
            with Image.open(root/e['path']) as image:a=np.asarray(image.convert('RGB')).copy()
            with Image.open(root/empty[e['matched_group']]['path']) as image:b=np.asarray(image.convert('RGB')).copy()
            edit=torch.from_numpy((a!=b).any(2)).reshape(32,2,32,2).any(3).any(1)
            region=F.max_pool2d(edit.float()[None,None],3,1,1)[0,0].bool()
            image=torch.from_numpy(a).permute(2,0,1).float()/127.5-1
            patches=(PixelPatchTokenizer.patches(image[None])[0][region]*255).round().byte()
            samples.append(patches);filenames.append(e['filename'])
    raw,counts=torch.unique(torch.cat(samples),dim=0,return_counts=True)
    parent_bundle=torch.load(parent,map_location='cpu',weights_only=True);old=parent_bundle['codebook']
    old_keys={row.numpy().tobytes() for row in (old*255).round().byte()}
    keep=torch.tensor([row.numpy().tobytes() not in old_keys for row in raw])
    raw=raw[keep];counts=counts[keep]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    points=raw.float().to(device)/255
    _,errors=assign(points,old.to(device))
    frequency=counts.to(device).float().sqrt()
    selected=[]
    # Farthest-error coverage keeps every prototype an actual training patch.
    for step in range(min(1024,len(points))):
        index=int((errors*frequency).argmax())
        if float(errors[index])<1e-10:break
        selected.append(index)
        distance=(points-points[index]).square().sum(1)
        errors=torch.minimum(errors,distance);errors[index]=0
        if (step+1)%256==0:print(f'Added {step+1} training detail patches',flush=True)
    additions=points[selected].cpu();book=torch.cat([old,additions])
    assert torch.equal(book[:len(old)],old)
    assert len({row.numpy().tobytes() for row in (book*255).round().byte()})==len(book)
    out.parent.mkdir(exist_ok=False)
    provenance=dict(parent_checkpoint=str(parent),parent_sha256=identity['checkpoint_sha256'],
                    manifest_sha256=identity['manifest_sha256'],retained_tokens=len(old),added_tokens=len(additions),
                    selection='8 evenly spaced sorted training filenames per familiar campsite combination; edited patch region plus one-patch border',
                    method='Frequency-weighted farthest-error coverage; actual RGB patches, no averaged prototypes',
                    training_filenames=filenames,training_unique_detail_patches=len(raw),
                    validation_used=False,test_used=False,snow_campsite_used=False,seed=736701)
    torch.save(dict(model_type='pixel_patch_v1',codebook=book,
        config=dict(num_embeddings=len(book),patch_size=2,in_channels=3),fit=provenance),out)
    (out.parent/'fit.json').write_text(json.dumps(provenance,indent=2))
    assert hashlib.sha256(parent.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    print(f'Saved separate candidate: {len(old)} -> {len(book)} tokens, fitted from {len(filenames)} training images',flush=True)


if __name__=='__main__':main()
