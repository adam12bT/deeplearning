import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];status=root/'reports/ar_insertion_pipeline.json'
    def stage(value,**extra):status.write_text(json.dumps(dict(stage=value,**extra)))
    def run(module,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',module],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        stage('training');run('training.train_ar_inserter','ar_insertion_train.log')
        state=json.loads((root/'runs/ar_object_insertion_pilot/status.json').read_text())
        if state['status']=='stopped':stage('stopped');return
        stage('familiar_sampling');run('evaluation.sample_ar_inserter','ar_insertion_samples.log')
        stage('familiar_review_ready')
    except BaseException as error:stage('failed',error=str(error));raise


if __name__=='__main__':main()
