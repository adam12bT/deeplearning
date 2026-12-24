"""Serve the deployed model inside this container (CPU), swappable without a restart.

A release is model.pt + tokenizer.pt + release.json in the release repo, pinned
to a full commit SHA and verified by SHA-256 before it can serve.
"""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import threading
import time

import torch
from PIL import Image

FIELDS = ('sky', 'landform', 'ground', 'water', 'objects')


@dataclass(frozen=True)
class Pointer:
    """Where a release lives. revision must be a full commit SHA."""
    version: str
    repo_id: str
    revision: str
    path: str
    checkpoint_sha256: str

    def to_dict(self): return dict(self.__dict__)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LoadedModel:
    def __init__(self, pointer, directory):
        from mlops.release import verify_release
        from tokenizer.pixel_patches import PixelPatchTokenizer
        from transformer.compositional import CompositionalConfig, CompositionalTransformer
        directory = Path(directory)
        metadata = verify_release(directory)
        if metadata['checkpoint_sha256'] != pointer.checkpoint_sha256:
            raise ValueError('Release does not match the deployment record')
        bundle = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
        if sha(directory / 'tokenizer.pt') != bundle['tokenizer']['checkpoint_sha256']:
            raise ValueError('Tokenizer does not match the model')
        codec = torch.load(directory / 'tokenizer.pt', map_location='cpu', weights_only=True)
        self.pointer = pointer; self.metadata = metadata
        self.tokenizer = PixelPatchTokenizer(codec['codebook']).eval()
        self.model = CompositionalTransformer(CompositionalConfig(**bundle['config'])).eval()
        self.model.load_state_dict(bundle['model_state'])
        self.fields = bundle['conditions_metadata']['condition_fields']
        self.names = bundle['conditions_metadata']['condition_names']
        self.grid = bundle['tokenizer']['grid']
        self.epoch = bundle['epoch']
        self.parameters = sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def generate(self, scene, seed, temperature=1.):
        """Return (64x64 PNG bytes, seconds)."""
        if list(self.fields) != list(FIELDS): raise ValueError('Unexpected model controls')
        for field in FIELDS:
            if scene[field] not in self.names[field]: raise ValueError(f'Unsupported {field}')
        began = time.perf_counter()
        torch.manual_seed(int(seed))
        conditions = torch.tensor([[self.names[f].index(scene[f]) for f in FIELDS]])
        tokens = self.model.generate_cached(conditions, temperature=float(temperature), top_k=50)
        h, w = self.grid
        pixels = ((self.tokenizer.decode_from_indices(tokens.reshape(1, h, w))[0] + 1) / 2).clamp(0, 1)
        array = (pixels.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        buffer = io.BytesIO(); Image.fromarray(array).save(buffer, format='PNG')
        return buffer.getvalue(), time.perf_counter() - began


def download_release(pointer, cache_dir, token=None):
    from huggingface_hub import snapshot_download
    if len(pointer.revision) != 40: raise ValueError('Use an immutable full commit SHA')
    root = snapshot_download(pointer.repo_id, repo_type='model', revision=pointer.revision, token=token,
                             allow_patterns=[pointer.path + '/*'], cache_dir=str(cache_dir))
    return Path(root) / pointer.path


class ModelHolder:
    """The model the public generator uses. Only a verified, smoke-tested model is swapped in."""
    def __init__(self, cache_dir, token=None, downloader=download_release):
        self.cache_dir = Path(cache_dir); self.token = token; self.download = downloader
        self.current = None; self.error = None; self.loading = False
        self._swap = threading.Lock(); self._generate = threading.Lock()

    def prepare(self, pointer, smoke_seed=0):
        """Download, verify and generate one test image; return (model, smoke info). Does not swap."""
        model = LoadedModel(pointer, self.download(pointer, self.cache_dir, self.token))
        scene = dict(sky='day', landform='mountains', ground='grass', water='lake', objects='trees')
        png, seconds = model.generate(scene, smoke_seed)
        with Image.open(io.BytesIO(png)) as image:
            if image.size != (64, 64) or image.format != 'PNG': raise ValueError('Smoke image has the wrong format')
        return model, dict(seed=smoke_seed, seconds=round(seconds, 2), scene=scene, bytes=len(png))

    def swap(self, model):
        with self._swap:
            self.current = model; self.error = None

    def load(self, pointer):
        self.loading = True
        try:
            model, _ = self.prepare(pointer)
            self.swap(model)
        except Exception as error:
            self.error = f'{type(error).__name__}: {error}'[:300]
            raise
        finally:
            self.loading = False

    def generate(self, scene, seed, temperature):
        model = self.current
        if model is None: return None
        with self._generate:
            png, seconds = model.generate(scene, seed, temperature)
        return model, png, seconds


def registry_pointer(registry_path):
    """The approved release in models/registry.json: the default before any deploy."""
    registry = json.loads(Path(registry_path).read_text())
    version = registry['active_version']; record = registry['releases'][version]
    remote = record['remote']
    return Pointer(version, remote['repo_id'], remote['revision'], remote['path'], record['checkpoint_sha256'])
