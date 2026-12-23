"""Create a separate, function-preserving conditioned-model initialization."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
from transformer.compositional import CompositionalConfig, CompositionalTransformer


def main():
    torch.set_num_threads(4)
    source = Path('checkpoints/model_composition_pilot/best.pt')
    target = Path('checkpoints/model_layer_conditioning_init/initial.pt')
    if target.exists():
        raise SystemExit('Initialization already exists')
    manifest = json.loads(Path('dataset_snow_candidate/manifest.json').read_text())
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in manifest), 'Snow campsite must remain excluded'
    parent = torch.load(source, map_location='cpu', weights_only=True)
    cfg = CompositionalConfig(**parent['config'])
    assert not cfg.layer_conditioning
    baseline = CompositionalTransformer(cfg).eval()
    baseline.load_state_dict(parent['model_state'])
    cfg = CompositionalConfig(**{**parent['config'], 'layer_conditioning': True})
    model = CompositionalTransformer(cfg).eval()
    missing, unexpected = model.load_state_dict(parent['model_state'], strict=False)
    assert not unexpected and set(missing)=={f'condition_projections.{i}.weight' for i in range(cfg.n_layer)}
    conditions = torch.zeros((1,len(cfg.condition_sizes)), dtype=torch.long)
    previous = torch.zeros((1,12),dtype=torch.long)
    with torch.inference_mode():
        torch.testing.assert_close(baseline._hidden(previous,conditions),model._hidden(previous,conditions),rtol=0,atol=0)
    target.parent.mkdir(parents=True)
    torch.save(dict(model_type='compositional_v2',epoch=0,config=asdict(cfg),model_state=model.state_dict(),
                    conditions_metadata=parent['conditions_metadata'],tokenizer=parent['tokenizer']),target)
    report = dict(parent=str(source),parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  initialization=str(target),exact_parent_outputs_verified=True,snow_campsite_examples=0,
                  parameters=sum(p.numel() for p in model.parameters()))
    target.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
