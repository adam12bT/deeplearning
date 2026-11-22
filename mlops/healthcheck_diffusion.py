"""Verify the loaded diffusion identity without allocating GPU time."""
import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--space', default='adamnouassida5/deeplearning')
    parser.add_argument('--timeout', type=int, default=600)
    args = parser.parse_args()
    from gradio_client import Client
    expected = json.loads((Path(__file__).resolve().parents[1] /
                           'deployment/diffusion_space/release.json').read_text())
    deadline = time.monotonic() + args.timeout
    while True:
        try:
            info = Client(args.space, verbose=False).predict(api_name='/model_info')
            if (info['model_version'] != expected['version'] or
                info['epoch'] != expected['epoch'] or
                info['checkpoint_sha256'] != expected['source_checkpoint_sha256']):
                raise RuntimeError('Hosted checkpoint identity differs from selected release')
            print(json.dumps(info, indent=2))
            return
        except RuntimeError:
            raise
        except Exception as error:
            if time.monotonic() >= deadline:
                raise RuntimeError('Space did not become healthy before the deadline') from error
            time.sleep(10)


if __name__ == '__main__':
    main()
