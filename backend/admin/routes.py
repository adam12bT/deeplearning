"""Admin API under /admin (served at /api/admin). Every route requires the login."""
import re

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from backend.admin.auth import COOKIE, HEADER, SESSION_SECONDS
from backend.admin.deploy import Busy
from backend.admin.github import GitHubError
from backend.admin.training import LaunchRefused
from backend.services import ServiceError
from mlops.run_request import RUN_ID

SAMPLE = re.compile(r'^[\w.-]{1,80}\.png$')


class Login(BaseModel):
    model_config = ConfigDict(extra='forbid')
    password: str = Field(max_length=200)


class StartRun(BaseModel):
    model_config = ConfigDict(extra='forbid')
    per_combination: int = Field(strict=True)
    epochs: int = Field(strict=True)
    batch_size: int = Field(strict=True)
    model_size: str
    seed: int = Field(default=26431, strict=True)


class Resume(BaseModel):
    model_config = ConfigDict(extra='forbid')
    epochs: int | None = Field(default=None, strict=True)


class TestScene(BaseModel):
    model_config = ConfigDict(extra='forbid')
    sky: str = Field(max_length=40)
    landform: str = Field(max_length=40)
    ground: str = Field(max_length=40)
    water: str = Field(max_length=40)
    objects: str = Field(max_length=40)


class TestGenerate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str = Field(max_length=80)
    scene: TestScene
    seed: int | None = Field(default=None, ge=0, le=2147483000, strict=True)
    temperature: float = Field(default=1., ge=.5, le=1.5, allow_inf_nan=False)
    count: int = Field(default=1, ge=1, le=4, strict=True)


class Deploy(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_id: str


def check_run_id(run_id):
    if not RUN_ID.match(run_id): raise ServiceError('invalid_run', 'Unknown run id.', 404)
    return run_id


def create_admin_router(runtime):
    router = APIRouter(prefix='/admin')
    auth = runtime.auth

    def same_site(request: Request):
        # Other sites cannot add this header to a cross-site request without CORS approval.
        if request.headers.get(HEADER) != '1':
            raise ServiceError('forbidden', 'Missing admin request header.', 403)

    def require_admin(request: Request):
        same_site(request)
        if not auth.configured:
            raise ServiceError('admin_not_configured', 'Set the ADMIN_PASSWORD secret to enable the admin page.', 503)
        if not auth.valid(request.cookies.get(COOKIE)):
            raise ServiceError('not_logged_in', 'Please log in.', 401)

    def need(component, name):
        if component is None:
            raise ServiceError('admin_not_configured', f'{name} is not configured on this server.', 503)
        return component

    @router.get('/session', dependencies=[Depends(same_site)])
    def session(request: Request):
        return dict(configured=auth.configured, authenticated=auth.valid(request.cookies.get(COOKIE)))

    @router.post('/login', dependencies=[Depends(same_site)])
    def login(body: Login, response: Response):
        wait = auth.locked_for()
        if wait: raise ServiceError('login_locked', f'Too many wrong passwords. Try again in {wait // 60 + 1} minutes.', 429)
        if not auth.configured:
            raise ServiceError('admin_not_configured', 'Set the ADMIN_PASSWORD secret to enable the admin page.', 503)
        token = auth.login(body.password)
        if not token: raise ServiceError('wrong_password', 'Wrong password.', 401)
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, secure=True,
                            samesite='strict', path='/')
        return dict(authenticated=True)

    @router.post('/logout', dependencies=[Depends(same_site)])
    def logout(request: Request, response: Response):
        auth.logout(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path='/', secure=True, httponly=True, samesite='strict')
        return dict(authenticated=False)

    @router.get('/overview', dependencies=[Depends(require_admin)])
    def overview():
        config = runtime.config
        holder = runtime.holder
        current = holder.current if holder else None
        deployments = None
        if runtime.deploy:
            try:
                deployments = runtime.deploy.record()
            except Exception as error:
                deployments = dict(error=f'Could not read deployments: {type(error).__name__}')
        return dict(limits=config['limits'], model_presets=config['model_presets'],
                    defaults=dict(per_combination=32, epochs=30, batch_size=16, model_size='large', seed=26431),
                    serving=dict(version=current.pointer.version if current else None,
                                 loading=bool(holder and holder.loading), error=holder.error if holder else None),
                    deployments=deployments, deploy_job=runtime.deploy.job if runtime.deploy else None,
                    mlflow=runtime.mlflow_enabled)

    @router.get('/runs', dependencies=[Depends(require_admin)])
    def runs():
        return dict(runs=need(runtime.runs, 'Run history').list())

    @router.get('/runs/{run_id}', dependencies=[Depends(require_admin)])
    def run(run_id: str):
        reader = need(runtime.runs, 'Run history')
        if f'runs/{check_run_id(run_id)}/pipeline.json' not in reader.tree():
            raise ServiceError('invalid_run', 'Unknown run id.', 404)
        return reader.summary(run_id, with_history=True)

    @router.get('/runs/{run_id}/samples/{name}', dependencies=[Depends(require_admin)])
    def sample(run_id: str, name: str):
        if not SAMPLE.match(name): raise ServiceError('invalid_sample', 'Unknown sample.', 404)
        data = need(runtime.runs, 'Run history').read_bytes(f'runs/{check_run_id(run_id)}/samples/{name}')
        if data is None: raise ServiceError('invalid_sample', 'Unknown sample.', 404)
        return Response(data, media_type='image/png', headers={'Cache-Control': 'private, max-age=3600'})

    @router.post('/runs', dependencies=[Depends(require_admin)])
    def start(body: StartRun):
        try:
            return need(runtime.training, 'Training launch').start(body.model_dump())
        except LaunchRefused as error:
            raise ServiceError('run_active', str(error), 409) from None
        except ValueError as error:
            raise ServiceError('invalid_settings', str(error), 422) from None
        except GitHubError as error:
            raise ServiceError('launch_failed', str(error), 502) from None

    @router.post('/runs/{run_id}/resume', dependencies=[Depends(require_admin)])
    def resume(run_id: str, body: Resume):
        try:
            return need(runtime.training, 'Training launch').resume(check_run_id(run_id), body.epochs)
        except LaunchRefused as error:
            raise ServiceError('resume_refused', str(error), 409) from None
        except ValueError as error:
            raise ServiceError('invalid_settings', str(error), 422) from None
        except GitHubError as error:
            raise ServiceError('launch_failed', str(error), 502) from None

    @router.post('/deploy', dependencies=[Depends(require_admin)])
    def deploy(body: Deploy):
        try:
            return need(runtime.deploy, 'Deployment').start('deploy', check_run_id(body.run_id))
        except Busy as error:
            raise ServiceError('deploy_busy', str(error), 409) from None

    @router.post('/rollback', dependencies=[Depends(require_admin)])
    def rollback():
        try:
            return need(runtime.deploy, 'Deployment').start('rollback')
        except Busy as error:
            raise ServiceError('deploy_busy', str(error), 409) from None

    @router.get('/playground', dependencies=[Depends(require_admin)])
    def playground():
        return need(runtime.playground, 'The test generator').options()

    @router.post('/playground/generate', dependencies=[Depends(require_admin)])
    def playground_generate(body: TestGenerate):
        from backend.admin.playground import PlaygroundError
        tool = need(runtime.playground, 'The test generator')
        try:
            return tool.generate(body.model, body.scene.model_dump(), body.seed, body.temperature, body.count)
        except PlaygroundError as error:
            raise ServiceError('test_refused', str(error), 422) from None
        except Exception as error:
            raise ServiceError('test_failed', f'Could not generate with this model: {type(error).__name__}: {error}'[:400], 502) from None

    @router.get('/deploy', dependencies=[Depends(require_admin)])
    def deploy_status():
        manager = need(runtime.deploy, 'Deployment')
        return dict(job=manager.job, record=manager.record())

    return router
