import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];status=root/'reports/refined_insertion_pipeline.json'
    parent=root/'checkpoints/object_insertion_pilot/best.pt';protected=hashlib.sha256(parent.read_bytes()).hexdigest()
    def state(stage,**extra):status.write_text(json.dumps(dict(stage=stage,**extra)))
    def run(args,logname):
        with (root/'reports'/logname).open('w') as stream:
            subprocess.run([sys.executable,'-u','-m',*args],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        state('training')
        run(['training.train_object_inserter','--run-dir','runs/object_insertion_refined',
             '--out-dir','checkpoints/object_insertion_refined','--init-from',str(parent),
             '--mask-policy','campsite_window','--epochs','8','--lr','0.00005'],'refined_insertion_train.log')
        current=json.loads((root/'runs/object_insertion_refined/status.json').read_text())
        if current['status']=='stopped':state('stopped');return
        assert hashlib.sha256(parent.read_bytes()).hexdigest()==protected
        state('sampling');run(['evaluation.compare_refined_insertion'],'refined_insertion_samples.log')
        state('completed')
    except BaseException as error:state('failed',error=str(error));raise


if __name__=='__main__':main()
