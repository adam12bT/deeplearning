"""Admin test generator: any scene, with the live model or any run's best checkpoint.

The admin picks every field from a list (all values the generator knows, even
combinations it never draws) and the model to test. Run checkpoints are turned
into the same verified bundle a deploy builds, but nothing is published and the
public model is never touched.
"""
import base64
from collections import OrderedDict
import secrets
import shutil
import tempfile
import threading
from pathlib import Path

from backend import vocabulary
from backend.inference import LoadedModel, Pointer

LIVE = 'live'
KEEP = 2   # run models kept in memory besides the live one


class PlaygroundError(ValueError):
    pass


class Playground:
    def __init__(self, holder, runs, publisher, cache_dir, token, downloader=None):
        self.holder = holder; self.runs = runs; self.publisher = publisher
        self.cache_dir = Path(cache_dir); self.token = token
        self.download = downloader or self._download
        self._models = OrderedDict(); self._load = threading.Lock()

    # ---------- what can be chosen ----------
    def options(self):
        current = self.holder.current if self.holder else None
        models = [dict(id=LIVE, label=f"Live model ({current.pointer.version if current else 'loading'})",
                       ready=current is not None, controls=current.names if current else None)]
        for run in (self.runs.list() if self.runs else []):
            if not run['has_best']: continue
            models.append(dict(id=run['run_id'], label=run['run_id'], state=run['state'], epoch=run['epoch'],
                               best_val_loss=run['best_val_loss'], ready=True, controls=None))
        return dict(fields=vocabulary.controls(), excluded=vocabulary.EXCLUDED, models=models)

    # ---------- loading a run's checkpoint ----------
    def _download(self, run_id, target):
        """best.pt + the tokenizer it trained with -> a verified bundle folder (like a deploy, unpublished)."""
        from huggingface_hub import hf_hub_download
        from mlops.release import build_bundle
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = hf_hub_download(self.runs.repo_id, f'runs/{run_id}/best.pt', repo_type='model',
                                         token=self.token, local_dir=tmp)
            tokenizer = self.publisher.run_tokenizer(run_id, tmp)
            record = build_bundle(run_id, checkpoint, tokenizer, target)
        return record['checkpoint_sha256']

    def model(self, model_id):
        if model_id == LIVE:
            current = self.holder.current if self.holder else None
            if current is None: raise PlaygroundError('The live model is still loading. Try again in a minute.')
            return current
        if model_id not in {m['id'] for m in self.options()['models']}:
            raise PlaygroundError('Unknown model, or that run has no best checkpoint yet.')
        # best.pt changes while a run trains, so its blob id is part of the key.
        blob = (self.runs.tree().get(f'runs/{model_id}/best.pt') or 'none')[:12]
        key = f'{model_id}-{blob}'
        with self._load:
            if key in self._models:
                self._models.move_to_end(key); return self._models[key]
            target = self.cache_dir / key
            if target.exists(): shutil.rmtree(target)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            digest = self.download(model_id, target)
            model = LoadedModel(Pointer(model_id, self.runs.repo_id, 'run-checkpoint', model_id, digest), target)
            self._models[key] = model
            while len(self._models) > KEEP:
                old, _ = self._models.popitem(last=False)
                shutil.rmtree(self.cache_dir / old, ignore_errors=True)
            return model

    # ---------- generating ----------
    def generate(self, model_id, scene, seed=None, temperature=1., count=1):
        fields = vocabulary.controls()
        for field in vocabulary.ORDER:
            if scene.get(field) not in fields[field]:
                raise PlaygroundError(f'Pick a value for {field}.')
        model = self.model(model_id)
        unknown = [f'{f}={scene[f]}' for f in vocabulary.ORDER if scene[f] not in model.names[f]]
        if unknown:
            raise PlaygroundError(f"This model was not trained with {', '.join(unknown)}.")
        seed = secrets.randbelow(2**31 - count) if seed is None else seed
        rule = vocabulary.excluded(scene)
        images = []
        lock = getattr(self.holder, '_generate', None) or threading.Lock()
        for offset in range(count):
            with lock:   # share the CPU fairly with the public generator
                png, seconds = model.generate(scene, seed + offset, temperature)
            images.append(dict(image_base64=base64.b64encode(png).decode(), seed=seed + offset,
                               seconds=round(seconds, 2)))
        return dict(model=model_id, version=model.pointer.version, epoch=model.epoch, scene=scene, images=images,
                    temperature=temperature, controls=model.names,
                    warning=(f'The generator never draws {vocabulary.describe_rule(rule)}, so the model has never '
                             'seen it: expect a blend.') if rule else None)
