"""Training-only sampling balance and spatial emphasis for new snow props."""
import json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset

NAMES=('original','campsite','snow_none','snow_trees','snow_igloo','snow_igloo_trees')
MASSES=(.4,.1,.1,.1,.15,.15)


def group(entry):
    if entry['ground']=='snow':return {'none':2,'trees':3,'igloo':4,'igloo_trees':5}[entry['objects']]
    return 1 if entry['objects']=='campsite' else 0


def region_weights(entry):
    weights=torch.ones(32,32)
    if entry['ground']=='snow':
        for x0,y0,x1,y1 in entry.get('placement_boxes',[]):
            if not (0<=x0<=x1<64 and 0<=y0<=y1<64):raise ValueError('Invalid prop footprint')
            weights[y0//2:y1//2+1,x0//2:x1//2+1]=4.
    return weights.flatten()


def sampling_weights(groups,masses=MASSES):
    masses=torch.as_tensor(masses,dtype=torch.double)
    if masses.shape!=(6,) or not torch.isfinite(masses).all() or (masses<=0).any() or not torch.isclose(masses.sum(),torch.tensor(1.,dtype=torch.double)):
        raise ValueError('Six positive sampling masses summing to one are required')
    counts=torch.bincount(groups,minlength=6)
    if (counts==0).any():raise ValueError('Feature pilot requires all six training strata')
    return (masses/counts)[groups],counts


def prepare(directory,datasets,masses=MASSES):
    identity=json.loads((directory/'tokenizer.json').read_text())
    manifest={e['filename']:e for e in json.loads((Path(identity['dataset_root'])/'manifest.json').read_text())}
    for split in ('train','val'):
        data=torch.load(directory/f'{split}_tokens.pt',map_location='cpu',weights_only=True,mmap=True)
        rows=[manifest[name] for name in data['filenames']]
        if any(e['split']!=split for e in rows):raise ValueError('Sampling split mismatch')
        groups=torch.tensor([group(e) for e in rows])
        weights=torch.stack([region_weights(e) for e in rows])
        datasets[split]=TensorDataset(*datasets[split].tensors,weights,groups)
    sampling,counts=sampling_weights(datasets['train'].tensors[3],masses)
    return datasets,sampling,dict(zip(NAMES,counts.tolist()))
