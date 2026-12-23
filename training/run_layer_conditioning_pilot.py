"""Bounded training experiment followed by the fixed campsite probes."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    run = root/'runs/layer_conditioning_pilot'
    run.mkdir(parents=True,exist_ok=True)
    command = [sys.executable,'-u','training/run_compositional_training.py',
               '--tokens-dir','checkpoints/tokens_expanded',
               '--out-dir','checkpoints/model_layer_conditioning',
               '--run-dir','runs/layer_conditioning_pilot',
               '--init-from','checkpoints/model_layer_conditioning_init/initial.pt',
               '--epochs','4','--batch-size','16','--lr','0.00003',
               '--warmup-steps','100','--patience','2','--feature-balanced','--mlflow']
    subprocess.run(command,cwd=root,check=True)
    with (run/'campfire_samples.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-m','evaluation.sample_campfire_composition',
                        '--checkpoint','checkpoints/model_layer_conditioning/best.pt',
                        '--out-dir','runs/layer_conditioning_pilot/campfire_comparison_seed731801'],
                       cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__': main()
