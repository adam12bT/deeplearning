"""Controlled objective ablation on a larger, independently split matched dataset."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    run=root/'runs/condition_consistency_experiment';run.mkdir(exist_ok=False)
    parent=root/'checkpoints/model_matched_candidate/best.pt'
    parent_hash=hashlib.sha256(parent.read_bytes()).hexdigest()
    def status(stage,**extra):(run/'pipeline_status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
    def command(arguments,log):
        with log.open('w') as stream:
            subprocess.run([sys.executable,'-u',*arguments],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    protocol=dict(parent=str(parent.relative_to(root)),parent_sha256=parent_hash,
        seed=26431,epochs=20,batch_size=16,lr=1e-5,patience=5,warmup_steps=200,
        per_combination=64,expected_images=40960,loss_weights={'control':0.,'consistency':.1},
        selection_metric='Unchanged six-stratum macro spatially weighted validation CE',
        objective='softplus(0.2 + correct_condition_region_NLL - wrong_condition_region_NLL)',
        limitations=['Teacher-forced discrimination is not free-running object detection.',
                     'Negative labels are familiar alternatives only; snow+campsite remains absent.',
                     'Single training seed; inspected target requests are development probes.',
                     'Early stopping may yield different epochs; compare equal-epoch samples too.'])
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    try:
        status('building_dataset')
        command(['-m','datasets.build_matched_candidate','--output','dataset_consistency_candidate',
                 '--per-combination','64','--seed','734201','--varied-layouts'],run/'dataset.log')
        status('extracting_tokens')
        command(['training/extract_tokens.py','--manifest','dataset_consistency_candidate/manifest.json',
                 '--search-root','dataset_consistency_candidate','--checkpoint','checkpoints/pixel_patches_expanded/tokenizer.pt',
                 '--output-dir','checkpoints/tokens_consistency_candidate','--batch-size','16'],run/'tokens.log')
        for profile,weight in protocol['loss_weights'].items():
            directory=run/profile;directory.mkdir()
            checkpoint=f'checkpoints/model_condition_{profile}'
            if (root/checkpoint).exists():raise RuntimeError('Candidate checkpoint directory already exists')
            status('training',profile=profile)
            command(['training/train_compositional.py','--tokens-dir','checkpoints/tokens_consistency_candidate',
                     '--out-dir',checkpoint,'--run-dir',str(directory),'--init-from',str(parent),
                     '--epochs','20','--batch-size','16','--lr','0.00001','--patience','5',
                     '--warmup-steps','200','--seed','26431','--feature-balanced','--sampling-profile','equal',
                     '--condition-consistency-weight',str(weight),'--preview-every','5','--mlflow'],directory/'train.log')
            if json.loads((directory/'status.json').read_text())['status']=='stopped':
                status('stopped',profile=profile);return
            status('sampling',profile=profile)
            command(['-m','evaluation.sample_campfire_composition','--checkpoint',checkpoint+'/best.pt',
                     '--out-dir',str(directory/'final_samples')],directory/'samples.log')
            assert hashlib.sha256(parent.read_bytes()).hexdigest()==parent_hash
        status('completed')
    except BaseException as error:
        status('failed',error=str(error));raise


if __name__=='__main__':main()
