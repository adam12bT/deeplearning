"""Sequential matched training runs: only training sampling masses differ."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    base=root/'runs/sampling_comparison_20ep'
    base.mkdir(exist_ok=False)
    parent=root/'checkpoints/model_layer_conditioning/best.pt'
    manifest=root/'dataset_snow_candidate/manifest.json'
    rows=json.loads(manifest.read_text())
    assert not any(e['ground']=='snow' and e['objects']=='campsite' for e in rows)
    schema=json.loads(manifest.with_name('schema.json').read_text())
    assert not any(e['split'] in ('train','val') and any(all(e[k]==v for k,v in rule.items())
                   for rule in schema['heldout_rules']) for e in rows)
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    protocol=dict(parent=str(parent.relative_to(root)),parent_sha256=digest(parent),
                  manifest_sha256=digest(manifest),seed=26431,epochs=20,batch_size=16,
                  learning_rate=3e-5,warmup_steps=200,patience=5,
                  current_masses=[.4,.1,.1,.1,.15,.15],equal_masses=[1/6]*6,
                  validation='Same six-stratum macro loss with 4x snow-prop region weighting',
                  evaluation='All 32 fixed development probes every five epochs and from validation-best checkpoint at end',
                  note='Single seed sampling ablation; inspected unseen requests are development probes, not pristine final tests.')
    (base/'protocol.json').write_text(json.dumps(protocol,indent=2))
    def status(**values):(base/'status.json').write_text(json.dumps(values,indent=2))
    try:
        for profile in ('current','equal'):
            run=f'runs/sampling_comparison_20ep/{profile}'
            checkpoint=f'checkpoints/model_sampling_20ep_{profile}'
            assert not (root/checkpoint).exists(), 'Refusing to overwrite existing candidate'
            status(status='running',active_profile=profile,stage='training')
            command=[sys.executable,'-u','training/train_compositional.py',
                     '--tokens-dir','checkpoints/tokens_expanded','--out-dir',checkpoint,
                     '--run-dir',run,'--init-from',str(parent),'--epochs','20',
                     '--batch-size','16','--lr','0.00003','--warmup-steps','200',
                     '--patience','5','--seed','26431','--feature-balanced',
                     '--sampling-profile',profile,'--preview-every','5','--mlflow']
            (root/run).mkdir()
            with (root/run/'train.log').open('w') as log:
                subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
            if json.loads((root/run/'status.json').read_text())['status']=='stopped':
                status(status='stopped',active_profile=profile)
                return
            status(status='running',active_profile=profile,stage='final_sampling')
            with (root/run/'final_samples.log').open('w') as log:
                subprocess.run([sys.executable,'-u','-m','evaluation.sample_campfire_composition',
                    '--checkpoint',checkpoint+'/best.pt','--out-dir',run+'/final_samples'],
                    cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
            assert digest(parent)==protocol['parent_sha256']
            assert digest(manifest)==protocol['manifest_sha256']
        status(status='completed',profiles=['current','equal'])
    except BaseException as error:
        status(status='failed',error=str(error))
        raise


if __name__=='__main__':main()
