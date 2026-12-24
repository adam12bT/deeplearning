"""One validated description of a training run, shared by Kaggle and the admin API."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import secrets

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = re.compile(r'^run-\d{8}-\d{6}-[0-9a-f]{6}$')
COMMIT = re.compile(r'^[0-9a-f]{40}$')


def load_config(path=None):
    return json.loads(Path(path or ROOT / 'configs/training.json').read_text())


def new_run_id(now=None):
    now = now or datetime.now(timezone.utc)
    return f'run-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}'


@dataclass(frozen=True)
class RunRequest:
    run_id: str
    git_commit: str
    per_combination: int = 32
    epochs: int = 30
    batch_size: int = 16
    model_size: str = 'large'
    seed: int = 26431
    lr: float = 3e-4
    patience: int = 6
    resume: bool = False

    def validate(self, config=None):
        config = config or load_config()
        limits = config['limits']
        types = {'run_id': str, 'git_commit': str, 'model_size': str, 'resume': bool, 'lr': (int, float)}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            expected = types.get(name, int)
            # bool is an int subclass; only `resume` may be a bool.
            if not isinstance(value, expected) or (expected is not bool and isinstance(value, bool)):
                raise ValueError(f'Invalid type for {name}')
        if not RUN_ID.match(self.run_id): raise ValueError('Invalid run id')
        if not COMMIT.match(self.git_commit): raise ValueError('git_commit must be a full 40-character SHA')
        low, high = limits['per_combination']
        if not low <= self.per_combination <= high or self.per_combination % 8:
            raise ValueError(f'Images per combination must be a multiple of 8 between {low} and {high}')
        low, high = limits['epochs']
        if not low <= self.epochs <= high: raise ValueError(f'Epochs must be between {low} and {high}')
        if self.batch_size not in limits['batch_sizes']:
            raise ValueError(f'Batch size must be one of {limits["batch_sizes"]}')
        if self.model_size not in config['model_presets']: raise ValueError('Unknown model size')
        if not 0 <= self.seed < 2**31: raise ValueError('Seed out of range')
        if not 0 < self.lr <= 1e-2: raise ValueError('Learning rate out of range')
        if not 0 <= self.patience <= 100: raise ValueError('Patience out of range')
        return self

    def model(self, config=None):
        return dict((config or load_config())['model_presets'][self.model_size])

    def to_dict(self): return asdict(self)

    @classmethod
    def from_dict(cls, data, config=None):
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown: raise ValueError(f'Unknown settings: {sorted(unknown)}')
        return cls(**data).validate(config)
