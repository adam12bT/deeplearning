"""Entry point of the Docker Space: one FastAPI process on port 7860.

    /api/...            the API (backend.app), same origin as the pages
    /admin/mlflow/...   the MLflow dashboard, admin login required (proxied to 127.0.0.1)
    /...                the built React app, including /admin

The Space disk may reset: MLflow is only a view, rebuilt from the Hugging Face
run repo by a background sync; models come from the HF release repo.

    uvicorn backend.space:app --host 0.0.0.0 --port 7860 --workers 1
"""
from contextlib import asynccontextmanager
from http.cookiejar import CookieJar, DefaultCookiePolicy
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from starlette.background import BackgroundTask

from backend.admin.auth import COOKIE
from backend.app import create_app
from backend.settings import ROOT, Settings

logger = logging.getLogger('pixel_api')
MLFLOW_PREFIX = '/admin/mlflow'
# Not forwarded: hop-by-hop headers, and Origin/Referer, because MLflow would
# reject the Space's public origin. Login was already checked here, and the
# SameSite=Strict cookie keeps other sites out.
DROP_REQUEST = {'host', 'connection', 'keep-alive', 'transfer-encoding', 'te', 'trailer', 'upgrade',
                'proxy-authorization', 'origin', 'referer', 'cookie', 'content-length'}
DROP_RESPONSE = {'connection', 'keep-alive', 'transfer-encoding', 'te', 'trailer', 'upgrade', 'set-cookie'}


class MlflowService:
    """Runs `mlflow server` on localhost and keeps it in step with the HF run repo."""

    def __init__(self, url, directory, hf_repo=None, token=None, interval=120):
        self.url = url.rstrip('/'); self.directory = Path(directory)
        self.hf_repo = hf_repo; self.token = token; self.interval = interval
        self.process = None; self.last_sync = None; self._stop = threading.Event()

    def start(self):
        from mlops.tracking import local_tracking_uri
        port = httpx.URL(self.url).port or 5000
        artifacts = self.directory / 'files'; artifacts.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'mlflow', 'server', '--backend-store-uri', local_tracking_uri(),
                   '--default-artifact-root', artifacts.as_uri(), '--host', '127.0.0.1', '--port', str(port),
                   '--workers', '1', '--static-prefix', MLFLOW_PREFIX]
        self.process = subprocess.Popen(command)
        threading.Thread(target=self._sync_loop, daemon=True).start()

    def ready(self):
        try:
            return httpx.get(f'{self.url}{MLFLOW_PREFIX}/health', timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    def _sync_loop(self):
        # Wait for the server to create the database before writing to it.
        for _ in range(180):
            if self._stop.is_set() or self.ready(): break
            time.sleep(1)
        if not (self.hf_repo and self.token):
            logger.warning('HF_TOKEN not set: the MLflow dashboard will stay empty'); return
        from mlops.mlflow_sync import HFRunSource, sync_all
        source = HFRunSource(self.hf_repo, self.token, self.directory / 'sync')
        while not self._stop.is_set():
            try:
                results = sync_all(source, cache_dir=self.directory / 'sync')
                self.last_sync = dict(time=time.time(), runs=len(results))
            except Exception as error:   # network or HF trouble: try again next round
                logger.warning('MLflow sync failed: %s', type(error).__name__)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(10)
            except subprocess.TimeoutExpired: self.process.kill()


def create_space_app(settings=None, runtime=None, dist=None, mlflow=None):
    settings = settings or Settings.from_env()
    if runtime is None:
        from backend.runtime import build_runtime
        runtime = build_runtime(settings)
    dist = Path(dist or os.getenv('FRONTEND_DIST') or ROOT / 'frontend/dist').resolve()
    if mlflow is None and settings.mlflow_url:
        from mlops.tracking import local_directory
        mlflow = MlflowService(settings.mlflow_url, local_directory(), runtime.config.get('checkpoint_repo'),
                               settings.hf_token)
    api = create_app(settings, runtime)

    @asynccontextmanager
    async def lifespan(app):
        # A mounted app's own lifespan does not run, so start its work here.
        runtime.load_live_model()
        if mlflow: mlflow.start()
        yield
        if mlflow: mlflow.stop()
        await client.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # A jar that accepts no cookies: MLflow never sees or sets browser state.
    client = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5),
                               cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])))

    @app.api_route(MLFLOW_PREFIX, methods=['GET'])
    async def mlflow_root():
        return RedirectResponse(MLFLOW_PREFIX + '/')

    @app.api_route(MLFLOW_PREFIX + '/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE'])
    async def mlflow_proxy(path: str, request: Request):
        if not runtime.auth.valid(request.cookies.get(COOKIE)):
            if request.method == 'GET' and 'text/html' in request.headers.get('accept', ''):
                return RedirectResponse('/admin')
            return PlainTextResponse('Please log in at /admin.', 401)
        if not mlflow:
            return PlainTextResponse('MLflow is not enabled on this server.', 503)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST}
        upstream = client.build_request(request.method, f'{mlflow.url}{MLFLOW_PREFIX}/{path}',
                                        params=request.query_params, headers=headers,
                                        content=await request.body())
        try:
            response = await client.send(upstream, stream=True)
        except httpx.HTTPError:
            return PlainTextResponse('MLflow is starting. Refresh in a few seconds.', 503)
        kept = {k: v for k, v in response.headers.items() if k.lower() not in DROP_RESPONSE}
        return StreamingResponse(response.aiter_raw(), status_code=response.status_code, headers=kept,
                                 background=BackgroundTask(response.aclose))

    app.mount('/api', api)

    @app.get('/{path:path}', include_in_schema=False)
    def page(path: str):
        if not (dist / 'index.html').is_file():
            return PlainTextResponse('The web app is not built. Run npm run build in frontend/.', 503)
        file = (dist / path).resolve()
        if path and file.is_file() and dist in file.parents:
            cache = 'public, max-age=31536000, immutable' if path.startswith('assets/') else 'no-cache'
            return FileResponse(file, headers={'Cache-Control': cache})
        if path.startswith('api/') or '.' in path.rsplit('/', 1)[-1]:
            return PlainTextResponse('Not found', 404)
        # Every other path is a page of the single-page app (/, /admin, ...).
        return FileResponse(dist / 'index.html', headers={'Cache-Control': 'no-cache'})

    app.state.runtime = runtime; app.state.mlflow = mlflow
    return app


def __getattr__(name):
    # uvicorn reads backend.space:app; tests import the module without building it.
    if name == 'app':
        globals()['app'] = create_space_app()
        return globals()['app']
    raise AttributeError(name)
