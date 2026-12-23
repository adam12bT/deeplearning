import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];status=root/'reports/diffusion_edge_pipeline.json'
    parent='checkpoints/diffusion_ground_refinement/best.pt'
    candidate='checkpoints/diffusion_edge_refinement/best.pt'
    def state(stage,**extra):status.write_text(json.dumps(dict(stage=stage,**extra)))
    def run(module,args,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',module,*args],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        state('training')
        run('training.refine_diffusion_ground',['--parent',parent,'--run-dir','runs/diffusion_edge_refinement',
            '--out-dir','checkpoints/diffusion_edge_refinement','--foreground-weight','.5','--edge-weight','.5','--seed','737701'],
            'diffusion_edge_train.log')
        current=json.loads((root/'runs/diffusion_edge_refinement/status.json').read_text())
        if current['status']=='stopped':state('stopped');return
        state('general_comparison')
        run('evaluation.compare_diffusion_ground',['--baseline',parent,'--candidate',candidate,
            '--out','runs/diffusion_edge_refinement/comparison'],'diffusion_edge_comparison.log')
        state('night_comparison')
        run('evaluation.inspect_night_diffusion',['--baseline',parent,'--candidate',candidate,
            '--out','runs/diffusion_edge_refinement/night_detail'],'diffusion_edge_night.log')
        state('completed')
    except BaseException as error:state('failed',error=str(error));raise


if __name__=='__main__':main()
