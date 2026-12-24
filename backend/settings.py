from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    hf_token: str | None
    hf_space: str
    cors_origins: tuple[str,...]
    registry_path: Path
    # 'remote' calls the Gradio Space (previous behaviour); 'local' serves the
    # deployed model inside this container (the Docker Space).
    inference_mode: str = 'remote'
    admin_password: str = ''
    session_secret: str = ''
    github_token: str = ''
    data_dir: Path = ROOT/'artifacts/space'
    mlflow_url: str = ''

    @classmethod
    def from_env(cls):
        return cls(groq_api_key=os.getenv('GROQ_API_KEY',''),
                   groq_model=os.getenv('GROQ_MODEL','qwen/qwen3.8-27b'),
                   hf_token=os.getenv('HF_TOKEN') or None,
                   hf_space=os.getenv('HF_SPACE','adamnouassida5/deeplearning'),
                   cors_origins=tuple(x.strip() for x in os.getenv('CORS_ORIGINS','http://localhost:5173').split(',') if x.strip()),
                   registry_path=ROOT/'models/registry.json',
                   inference_mode=os.getenv('INFERENCE_MODE','remote'),
                   admin_password=os.getenv('ADMIN_PASSWORD',''),
                   session_secret=os.getenv('SESSION_SECRET',''),
                   github_token=os.getenv('GITHUB_TOKEN',''),
                   data_dir=Path(os.getenv('DATA_DIR') or ROOT/'artifacts/space'),
                   mlflow_url=os.getenv('MLFLOW_INTERNAL_URL',''))
