import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];status=root/'reports/diffusion_tent_pipeline.json'
    parent='checkpoints/diffusion_edge_refinement/best.pt'
    candidate='checkpoints/diffusion_tent_refinement/best.pt'
    def stage(name,**extra):status.write_text(json.dumps(dict(stage=name,**extra)))
    def run(module,args,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',module,*args],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        stage('training')
        run('training.refine_diffusion_ground',['--parent',parent,'--run-dir','runs/diffusion_tent_refinement',
            '--out-dir','checkpoints/diffusion_tent_refinement','--foreground-weight','.5',
            '--edge-weight','.5','--tent-weight','.75','--seed','737901'],'diffusion_tent_train.log')
        current=json.loads((root/'runs/diffusion_tent_refinement/status.json').read_text())
        if current['status']=='stopped':stage('stopped');return
        stage('general_comparison')
        run('evaluation.compare_diffusion_ground',['--baseline',parent,'--candidate',candidate,
            '--out','runs/diffusion_tent_refinement/comparison'],'diffusion_tent_comparison.log')
        stage('night_comparison')
        run('evaluation.inspect_night_diffusion',['--baseline',parent,'--candidate',candidate,
            '--out','runs/diffusion_tent_refinement/night_detail'],'diffusion_tent_night.log')
        stage('completed')
    except BaseException as error:stage('failed',error=str(error));raise


if __name__=='__main__':main()
