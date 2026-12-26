"""Builds the admin and serving components that the configured secrets allow."""
from dataclasses import dataclass
import logging
import threading

from backend.admin.auth import Auth

logger = logging.getLogger('pixel_api')


@dataclass
class Runtime:
    auth: Auth
    config: dict
    holder: object = None      # local model (INFERENCE_MODE=local)
    runs: object = None        # run history (HF_TOKEN)
    training: object = None    # start/resume (HF_TOKEN + GITHUB_TOKEN)
    deploy: object = None      # deploy/roll back (local model + HF_TOKEN)
    playground: object = None  # admin test generator (local model + HF_TOKEN)
    mlflow_enabled: bool = False
    default_pointer: object = None   # callable: the registry's approved release

    def load_live_model(self):
        """Load the deployed model in the background; generation waits until ready."""
        if self.holder is None: return None

        def work():
            try:
                pointer = self.deploy.active_pointer() if self.deploy else None
            except Exception as error:
                logger.warning('Could not read deployments, using the registry model: %s', type(error).__name__)
                pointer = None
            try:
                self.holder.load(pointer or self.default_pointer())
                logger.info('Serving %s', self.holder.current.pointer.version)
            except Exception as error:
                logger.error('Model load failed: %s', self.holder.error)
        thread = threading.Thread(target=work, daemon=True); thread.start()
        return thread


def build_runtime(settings):
    from mlops.run_request import load_config
    config = load_config()
    runtime = Runtime(auth=Auth(settings.admin_password, settings.session_secret), config=config,
                      mlflow_enabled=bool(settings.mlflow_url))
    from backend.inference import registry_pointer
    runtime.default_pointer = lambda: registry_pointer(settings.registry_path)
    token = settings.hf_token
    publisher = None
    if settings.inference_mode == 'local':
        from backend.inference import ModelHolder
        runtime.holder = ModelHolder(settings.data_dir / 'models', token)
    if token:
        from backend.admin.runs import RunReader
        runtime.runs = RunReader(config['checkpoint_repo'], token, config)
    if token and settings.github_token:
        from backend.admin.github import GitHubLauncher
        from backend.admin.training import TrainingLauncher
        from mlops.checkpoint_store import CheckpointStore
        github = GitHubLauncher(settings.github_token, config['github']['repository'],
                                config['github']['workflow'], config['github']['ref'])
        runtime.runs.launch_status = github.launch_status
        runtime.training = TrainingLauncher(runtime.runs, CheckpointStore(config['checkpoint_repo'], token),
                                            github, config)
    if token and runtime.holder is not None:
        from backend.admin.deploy import DeploymentStore, DeployManager, ReleasePublisher
        publisher = ReleasePublisher(config['release_repo'], config['checkpoint_repo'], settings.registry_path,
                                     config, token)
        runtime.deploy = DeployManager(
            runtime.holder, DeploymentStore(config['release_repo'], token),
            publisher, runtime.runs, runtime.default_pointer)
    if runtime.holder is not None:
        # Without HF_TOKEN only the live model can be tested.
        from backend.admin.playground import Playground
        runtime.playground = Playground(runtime.holder, runtime.runs, publisher if token else None,
                                        settings.data_dir / 'playground', token)
    return runtime
