"""Build and validate a candidate, then queue its GPU work behind existing runs."""
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    root=Path(__file__).resolve().parents[1]
    run=root/'runs/matched_candidate_training';run.mkdir(exist_ok=False)
    def state(stage,**extra):
        (run/'pipeline_status.json').write_text(json.dumps(dict(stage=stage,**extra),indent=2))
    def command(args,logname):
        with (run/logname).open('w') as log:
            subprocess.run([sys.executable,'-u',*args],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        state('building_dataset')
        command(['-m','datasets.build_matched_candidate'],'dataset.log')
        state('waiting_for_sampling_comparison')
        while True:
            previous=json.loads((root/'runs/sampling_comparison_20ep/status.json').read_text())
            if previous['status']=='completed':break
            if previous['status'] in ('failed','stopped'):
                state('blocked',reason='Previous experiment stopped or failed; not starting another training run')
                return
            time.sleep(30)
        state('extracting_tokens')
        command(['training/extract_tokens.py','--manifest','dataset_matched_candidate/manifest.json',
                 '--search-root','dataset_matched_candidate','--checkpoint','checkpoints/pixel_patches_expanded/tokenizer.pt',
                 '--output-dir','checkpoints/tokens_matched_candidate','--batch-size','16'],'tokens.log')
        state('training')
        command(['training/train_compositional.py','--tokens-dir','checkpoints/tokens_matched_candidate',
                 '--out-dir','checkpoints/model_matched_candidate','--run-dir','runs/matched_candidate_training',
                 '--init-from','checkpoints/model_layer_conditioning/best.pt','--epochs','20',
                 '--batch-size','16','--lr','0.00003','--warmup-steps','200','--patience','5',
                 '--seed','26431','--feature-balanced','--sampling-profile','equal','--preview-every','5','--mlflow'],'train.log')
        if json.loads((run/'status.json').read_text())['status']=='stopped':
            state('stopped');return
        state('sampling')
        command(['-m','evaluation.sample_campfire_composition','--checkpoint','checkpoints/model_matched_candidate/best.pt',
                 '--out-dir','runs/matched_candidate_training/final_samples'],'final_samples.log')
        state('completed')
    except BaseException as error:
        state('failed',error=str(error));raise


if __name__=='__main__':main()
