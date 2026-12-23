"""Rank correct versus familiar counterfactual object controls on prop tokens."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset


def ranking_loss(correct_logits,wrong_logits,tokens,mask,margin=.2):
    positive=F.cross_entropy(correct_logits.float().transpose(1,2),tokens,reduction='none')
    negative=F.cross_entropy(wrong_logits.float().transpose(1,2),tokens,reduction='none')
    denominator=mask.sum(1).clamp_min(1)
    difference=((negative-positive)*mask).sum(1)/denominator
    return F.softplus(margin-difference).mean(),(difference>0).float().mean()


def prepare(directory,datasets):
    identity=json.loads((directory/'tokenizer.json').read_text())
    root=Path(identity['dataset_root'])
    schema=json.loads((root/'schema.json').read_text())
    if schema.get('split_unit')!='matched_background_group':
        raise ValueError('Consistency objective requires matched background groups')
    rows=json.loads((root/'manifest.json').read_text())
    if any(e['ground']=='snow' and e['objects']=='campsite' for e in rows):
        raise ValueError('Snow+campsite must remain excluded')
    manifest={e['filename']:e for e in rows}
    names=schema['condition_names']['objects']
    for split in ('train','val'):
        data=torch.load(directory/f'{split}_tokens.pt',map_location='cpu',weights_only=True)
        groups={}
        for i,name in enumerate(data['filenames']):
            e=manifest[name]
            if e['split']!=split:raise ValueError('Matched split mismatch')
            groups.setdefault(e['matched_group'],[]).append(i)
        masks=torch.zeros_like(data['tokens'],dtype=torch.float)
        negatives=data['conditions'].clone()
        for ids in groups.values():
            entries=[manifest[data['filenames'][i]] for i in ids]
            if len(ids)!=4 or len({(e['background_seed'],e['sky'],e['landform'],e['ground'],e['water']) for e in entries})!=1:
                raise ValueError('Incomplete or mixed matched group')
            pool=sorted(data['conditions'][ids,4].tolist())
            if len(set(pool))!=4:raise ValueError('Repeated object label in group')
            if names.index('none') not in pool:raise ValueError('Missing empty reference')
            group_tokens=data['tokens'][ids]
            # Resolve the reference by entry index; manifest order is arbitrary.
            empty=next(i for i in ids if int(data['conditions'][i,4])==names.index('none'))
            mask=(group_tokens!=data['tokens'][empty]).any(0).float()
            if not mask.any():raise ValueError('No visible object-token differences')
            masks[ids]=mask
            for i in ids:
                position=pool.index(int(data['conditions'][i,4]))
                offset=1+int(data['tokens'][i,0])%3
                negatives[i,4]=pool[(position+offset)%4]
        datasets[split]=TensorDataset(*datasets[split].tensors,masks,negatives)
    return datasets
