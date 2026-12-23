import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];status=root/'reports/diffusion_ground_pipeline.json'
    def stage(name,**extra):status.write_text(json.dumps(dict(stage=name,**extra)))
    def run(module,args,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',module,*args],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        stage('baseline_measurement');run('evaluation.compare_diffusion_ground',[],'diffusion_ground_baseline.log')
        stage('training');run('training.refine_diffusion_ground',[],'diffusion_ground_train.log')
        current=json.loads((root/'runs/diffusion_ground_refinement/status.json').read_text())
        if current['status']=='stopped':stage('stopped');return
        stage('comparison');run('evaluation.compare_diffusion_ground',
            ['--candidate','checkpoints/diffusion_ground_refinement/best.pt','--out','runs/diffusion_ground_refinement/comparison'],
            'diffusion_ground_comparison.log')
        stage('completed')
    except BaseException as error:stage('failed',error=str(error));raise


if __name__=='__main__':main()
