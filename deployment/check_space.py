"""After an upload: wait for the Space to build and run, then test it end to end.

    python deployment/check_space.py --space OWNER/NAME [--timeout 1800]

Fails (exit 1) on a build or runtime error, a timeout, or a broken smoke test:
health, the web app, the admin page, and one generated image from the
deployed model. Reads HF_TOKEN from the environment.
"""
import argparse
import base64
import os
import sys
import time

import httpx
from huggingface_hub import HfApi

FAILED = {'BUILD_ERROR', 'RUNTIME_ERROR', 'CONFIG_ERROR', 'NO_APP_FILE', 'DELETING', 'STOPPED', 'PAUSED'}
SCENE = dict(sky='day', landform='mountains', ground='grass', water='lake', objects='trees')


def fail(message):
    print(f'::error::{message}'); sys.exit(1)


def wait_running(api, space, deadline):
    sha = api.space_info(space).sha
    print(f'Waiting for {space} at {sha[:12]} to build and start')
    last = None
    while time.time() < deadline:
        info = api.space_info(space); raw = (info.runtime.raw if info.runtime else {}) or {}
        stage = raw.get('stage')
        if stage != last: print(f'  stage: {stage}'); last = stage
        if stage in FAILED and raw.get('sha', sha) == sha:
            fail(f'Space stage {stage}; open the Space logs to see why')
        if stage == 'SLEEPING':
            api.restart_space(space)
        if stage == 'RUNNING' and raw.get('sha', sha) == sha:
            return info.host or f'https://{info.subdomain}.hf.space'
        time.sleep(15)
    fail('Timed out waiting for the Space to start')


def smoke(base, deadline):
    client = httpx.Client(base_url=base, timeout=60, follow_redirects=True)
    health = {}
    while time.time() < deadline:   # the model loads in the background after start-up
        try:
            health = client.get('/api/health').json()
            if health.get('model_ready'): break
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(10)
    print('  health:', health)
    if not health.get('model_ready'): fail('The model did not finish loading')
    for path in ('/', '/admin'):
        page = client.get(path)
        if page.status_code != 200 or 'id="root"' not in page.text: fail(f'{path} returned {page.status_code}')
    session = client.get('/api/admin/session', headers={'X-Admin': '1'}).json()
    print('  admin login configured:', session.get('configured'))
    began = time.time()
    response = client.post('/api/v1/generations', json=dict(scene=SCENE, seed=0), timeout=300)
    if response.status_code != 200: fail(f'Generation returned {response.status_code}: {response.text[:300]}')
    result = response.json()
    if not base64.b64decode(result['image_base64']).startswith(b'\x89PNG'): fail('Generation did not return a PNG')
    print(f"  generated one image with {result['model_version']} in {time.time() - began:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--space', required=True)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    deadline = time.time() + args.timeout
    base = wait_running(HfApi(token=os.environ.get('HF_TOKEN')), args.space, deadline)
    smoke(base, deadline)
    print(f'{base} is up and serving.')


if __name__ == '__main__':
    main()
