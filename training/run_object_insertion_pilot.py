from pathlib import Path
import json
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    status=root/'reports/object_insertion_pipeline.json'
    try:
        status.write_text(json.dumps(dict(stage='training')))
        with (root/'reports/object_insertion_train.log').open('w') as log:
            subprocess.run([sys.executable,'-u','-m','training.train_object_inserter'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        state=json.loads((root/'runs/object_insertion_pilot/status.json').read_text())
        if state['status']=='stopped':status.write_text(json.dumps(dict(stage='stopped')));return
        status.write_text(json.dumps(dict(stage='sampling')))
        with (root/'reports/object_insertion_samples.log').open('w') as log:
            subprocess.run([sys.executable,'-u','-m','evaluation.sample_object_inserter'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
        status.write_text(json.dumps(dict(stage='completed')))
    except BaseException as error:
        status.write_text(json.dumps(dict(stage='failed',error=str(error))));raise


if __name__=='__main__':main()
