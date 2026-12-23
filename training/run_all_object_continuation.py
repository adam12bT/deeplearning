"""Lower-rate continuation of the all-object editor, with separate checkpoints."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    state_path=root/'reports/all_object_continuation_pipeline.json'
    parent=root/'checkpoints/all_object_insertion_fresh/best.pt'
    parent_hash=hashlib.sha256(parent.read_bytes()).hexdigest()
    def state(stage,**extra):state_path.write_text(json.dumps(dict(stage=stage,**extra),indent=2))
    def command(arguments,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u',*arguments],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        state('training',parent=str(parent.relative_to(root)),parent_sha256=parent_hash,
              max_additional_epochs=10,learning_rate=.00005)
        command(['-m','training.train_object_inserter','--tokens-dir','checkpoints/tokens_all_objects',
                 '--run-dir','runs/all_object_insertion_continued',
                 '--out-dir','checkpoints/all_object_insertion_continued',
                 '--init-from',str(parent),'--mask-policy','bbox','--epochs','10','--lr','0.00005'],
                 'all_object_continuation_train.log')
        current=json.loads((root/'runs/all_object_insertion_continued/status.json').read_text())
        if current['status']=='stopped':state('stopped');return
        state('sampling')
        command(['-m','evaluation.sample_object_inserter',
                 '--checkpoint','checkpoints/all_object_insertion_continued/best.pt',
                 '--tokens-dir','checkpoints/tokens_all_objects',
                 '--out','runs/all_object_insertion_continued/samples','--all-objects'],
                 'all_object_continuation_samples.log')
        assert hashlib.sha256(parent.read_bytes()).hexdigest()==parent_hash
        state('completed',parent_unchanged=True)
    except BaseException as error:state('failed',error=str(error));raise


if __name__=='__main__':main()
