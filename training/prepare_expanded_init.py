"""Transfer the selected large model into append-only visual/condition vocabularies."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from transformer.compositional import CompositionalConfig, CompositionalTransformer


def expand_model(parent,meta,old_book,new_book):
    old_meta=parent['conditions_metadata'];fields=meta['condition_fields']
    if fields!=old_meta['condition_fields']:raise ValueError('Condition fields reordered')
    for field in fields:
        old=old_meta['condition_names'][field];new=meta['condition_names'][field]
        if new[:len(old)]!=old or len(set(new))!=len(new):raise ValueError('Labels must append without reordering')
    if len(new_book)<len(old_book) or not torch.equal(new_book[:len(old_book)],old_book):
        raise ValueError('Existing visual token meanings changed')
    cfg=CompositionalConfig(**{**parent['config'],'condition_sizes':tuple(len(meta['condition_names'][f]) for f in fields),
                              'vocab_size':len(new_book)})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(731302);model=CompositionalTransformer(cfg)
    state=model.state_dict();source=parent['model_state']
    if set(state)!=set(source):raise ValueError('Architecture state mismatch')
    new_visual=new_book[len(old_book):]
    nearest=((new_visual[:,None]-old_book[None]).square().sum(-1)).argmin(1) if len(new_visual) else torch.empty(0,dtype=torch.long)
    for key,value in source.items():
        if state[key].shape==value.shape:state[key].copy_(value)
        elif key in ('token_emb.weight','lm_head.weight'):
            state[key][:len(value)].copy_(value)
            state[key][len(value):].copy_(value[nearest])
        elif key.startswith('condition_emb.') and key.endswith('.weight'):
            state[key][:len(value)].copy_(value)
            state[key][len(value):].copy_(value.mean(0).expand_as(state[key][len(value):]))
        else:raise ValueError(f'Unsupported shape change: {key}')
    model.load_state_dict(state)
    return model


def main():
    torch.set_num_threads(4)
    directory=Path('checkpoints/tokens_expanded');out=Path('checkpoints/model_expanded_large_init/initial.pt')
    if out.exists():raise SystemExit('Refusing overwrite')
    parent_path=Path('checkpoints/model_pixel_patches_larger/best.pt')
    parent=torch.load(parent_path,map_location='cpu',weights_only=True)
    registry=json.loads(Path('models/registry.json').read_text())['releases']['landscape-large-v1']
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest()==registry['checkpoint_sha256']
    meta=json.loads((directory/'condition_names.json').read_text());identity=json.loads((directory/'tokenizer.json').read_text())
    old_path=Path(parent['tokenizer']['checkpoint']);new_path=Path(identity['checkpoint'])
    assert hashlib.sha256(old_path.read_bytes()).hexdigest()==parent['tokenizer']['checkpoint_sha256']
    assert hashlib.sha256(new_path.read_bytes()).hexdigest()==identity['checkpoint_sha256']
    assert identity['grid']==parent['tokenizer']['grid'] and identity['tokenizer_type']==parent['tokenizer']['tokenizer_type']
    old=torch.load(old_path,map_location='cpu',weights_only=True)['codebook']
    new=torch.load(new_path,map_location='cpu',weights_only=True)['codebook']
    model=expand_model(parent,meta,old,new)
    out.parent.mkdir(parents=True)
    torch.save(dict(model_type='compositional_v2',config=asdict(model.cfg),model_state=model.state_dict(),
        conditions_metadata=meta,tokenizer=identity,epoch=0,tokens_dir=str(directory),
        initialization_only=True,parent_checkpoint=str(parent_path),parent_sha256=registry['checkpoint_sha256'],
        transfer='All original rows/weights retained. New visual rows copy nearest old patch weights; new conditions use field mean.'),out)
    info=dict(status='ready_not_training',parameters=sum(p.numel() for p in model.parameters()),
              config=asdict(model.cfg),initial_checkpoint=str(out),parent_epoch=parent['epoch'],
              limitation='Expanded softmax changes probabilities; new controls/prototypes are not learned yet.')
    Path('runs/expanded_large_preparation/initialization.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))


if __name__=='__main__':main()
