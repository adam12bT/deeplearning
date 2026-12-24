"""Deploy ships the tokenizer the run trained with: its own extended one, or the pinned base."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.admin.deploy import ReleasePublisher
from backend.settings import ROOT
from mlops.run_request import load_config

RUN = 'run-20261224-100000-aaaaaa'


class RunTokenizerTests(unittest.TestCase):
    def publisher(self, tokenizer):
        calls = []

        def download(repo_id, filename, **kwargs):
            calls.append((repo_id, filename, kwargs.get('revision')))
            path = Path(tempfile.mkdtemp()) / Path(filename).name
            path.write_text(json.dumps(dict(tokenizer=tokenizer)) if filename.endswith('run_config.json') else 'codec')
            return str(path)
        patcher = patch('huggingface_hub.hf_hub_download', download); patcher.start(); self.addCleanup(patcher.stop)
        config = load_config()
        return ReleasePublisher(config['release_repo'], config['checkpoint_repo'], ROOT / 'models/registry.json',
                                config, None, api=object()), calls

    def test_extended_run_uses_its_own_tokenizer(self):
        publisher, calls = self.publisher(dict(extended=True))
        publisher.run_tokenizer(RUN, tempfile.mkdtemp())
        self.assertEqual(calls[-1][:2], ('adamnouassida5/pixel-landscape-training', f'runs/{RUN}/tokenizer.pt'))

    def test_base_run_uses_the_pinned_release(self):
        publisher, calls = self.publisher(dict(extended=False))
        publisher.run_tokenizer(RUN, tempfile.mkdtemp())
        registry = json.loads((ROOT / 'models/registry.json').read_text())['releases']['landscape-large-v1']['remote']
        self.assertEqual(calls[-1], (registry['repo_id'], f"{registry['path']}/tokenizer.pt", registry['revision']))


if __name__ == '__main__':
    unittest.main()
