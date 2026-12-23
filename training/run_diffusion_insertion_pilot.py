import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];path=root/'reports/diffusion_insertion_pipeline.json'
    def state(stage,**extra):path.write_text(json.dumps(dict(stage=stage,**extra)))
    def run(module,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',module],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        state('training');run('training.train_diffusion_inserter','diffusion_insertion_train.log')
        current=json.loads((root/'runs/diffusion_insertion_pilot/status.json').read_text())
        if current['status']=='stopped':state('stopped');return
        state('familiar_sampling');run('evaluation.sample_diffusion_inserter','diffusion_insertion_samples.log')
        state('familiar_review_ready')
    except BaseException as error:state('failed',error=str(error));raise


if __name__=='__main__':main()
