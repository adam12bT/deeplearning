"""Run files in a private Hugging Face model repo, so they outlive a Kaggle session.

Layout: runs/<run_id>/{run_config.json,pipeline.json,history.json,last.pt,best.pt,...}
Only allowlisted names are uploaded; secrets and datasets never are.
"""
import json
from pathlib import Path
import re

ALLOWED = re.compile(r'^(run_config\.json|pipeline\.json|history\.json|validation\.json|status\.json|tokenizer_check\.json|tokenizer\.pt|'
                     r'last\.pt|best\.pt|train\.log|samples/[\w.-]+\.png)$')


class CheckpointStore:
    def __init__(self, repo_id, token=None, api=None):
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.repo_id = repo_id; self.api = api; self.token = token

    def _path(self, run_id, name):
        if not ALLOWED.match(name): raise ValueError(f'Refusing to store {name!r}')
        return f'runs/{run_id}/{name}'

    def upload(self, run_id, files, message):
        """files: {name_in_run: local Path}. One commit; missing local files are skipped."""
        from huggingface_hub import CommitOperationAdd
        operations = [CommitOperationAdd(path_in_repo=self._path(run_id, name), path_or_fileobj=str(path))
                      for name, path in files.items() if Path(path).is_file()]
        if operations:
            self.api.create_commit(repo_id=self.repo_id, repo_type='model', operations=operations,
                                   commit_message=message)
        return len(operations)

    def download(self, run_id, name, directory):
        """Return the local path, or None if the run has no such file."""
        from huggingface_hub import hf_hub_download
        try:
            from huggingface_hub.errors import EntryNotFoundError
        except ImportError:  # older huggingface_hub, as preinstalled on some Kaggle images
            from huggingface_hub.utils import EntryNotFoundError
        try:
            cached = hf_hub_download(self.repo_id, self._path(run_id, name), repo_type='model',
                                     token=self.token, local_dir=str(directory))
        except EntryNotFoundError:
            return None
        return Path(cached)

    def read_json(self, run_id, name, directory):
        path = self.download(run_id, name, directory)
        return json.loads(path.read_text()) if path else None
