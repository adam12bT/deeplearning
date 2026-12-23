"""Fresh tokens and a fresh multi-object editor; keep old generators untouched."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    state_path=root/'reports/all_object_codec_pipeline.json'
    protected_paths=[root/'checkpoints/model_condition_consistency/best.pt',root/'checkpoints/object_insertion_pilot/best.pt',root/'models/registry.json']
    protected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_paths}
    def state(stage,**extra):state_path.write_text(json.dumps(dict(stage=stage,**extra),indent=2))
    def command(arguments,log):
        with (root/'reports'/log).open('w') as stream:
            subprocess.run([sys.executable,'-u',*arguments],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        gate=json.loads((root/'runs/all_object_codec_audit/report.json').read_text())
        if not gate['passed']:raise ValueError('All-object codec gate has not passed')
        state('extracting_tokens')
        command(['training/extract_tokens.py','--manifest','dataset_consistency_candidate/manifest.json',
                 '--search-root','dataset_consistency_candidate',
                 '--checkpoint','checkpoints/pixel_patches_all_objects/tokenizer.pt',
                 '--output-dir','checkpoints/tokens_all_objects','--batch-size','16'],'all_object_tokens.log')
        state('training_from_scratch')
        command(['-m','training.train_object_inserter','--tokens-dir','checkpoints/tokens_all_objects',
                 '--run-dir','runs/all_object_insertion_fresh','--out-dir','checkpoints/all_object_insertion_fresh',
                 '--mask-policy','bbox','--epochs','12','--lr','0.0002'],'all_object_insertion_train.log')
        current=json.loads((root/'runs/all_object_insertion_fresh/status.json').read_text())
        if current['status']=='stopped':state('stopped');return
        state('sampling_all_objects')
        command(['-m','evaluation.sample_object_inserter',
                 '--checkpoint','checkpoints/all_object_insertion_fresh/best.pt',
                 '--tokens-dir','checkpoints/tokens_all_objects',
                 '--out','runs/all_object_insertion_fresh/samples','--all-objects'],'all_object_insertion_samples.log')
        for name,expected in protected.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
        state('completed',protected_hashes_verified=True)
    except BaseException as error:state('failed',error=str(error));raise


if __name__=='__main__':main()
