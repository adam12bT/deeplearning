"""Phase 7: the Space server — API under /api, the React app, and MLflow behind the admin login."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from fastapi.testclient import TestClient

from backend.admin.auth import Auth
from backend.runtime import Runtime
from backend.settings import Settings
from backend.space import MLFLOW_PREFIX, create_space_app
from mlops.run_request import load_config

HEADERS = {'X-Admin': '1'}


class FakeMlflow(BaseHTTPRequestHandler):
    seen = []

    def _answer(self):
        length = int(self.headers.get('content-length') or 0)
        body = self.rfile.read(length) if length else b''
        FakeMlflow.seen.append(dict(method=self.command, path=self.path, origin=self.headers.get('origin'),
                                    cookie=self.headers.get('cookie'), body=body.decode()))
        data = json.dumps(dict(path=self.path)).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.send_header('Set-Cookie', 'x=1')
        self.end_headers(); self.wfile.write(data)

    do_GET = do_POST = _answer
    def log_message(self, *args): pass


class Upstream:
    def __init__(self, url): self.url = url
    def start(self): pass
    def stop(self): pass


class SpaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.dist = root / 'dist'; (self.dist / 'assets').mkdir(parents=True)
        (self.dist / 'index.html').write_text('<!doctype html><div id="root"></div>')
        (self.dist / 'assets/app-1234.js').write_text('console.log(1)')
        (root / 'secret.txt').write_text('outside dist')
        registry = root / 'registry.json'
        registry.write_text(json.dumps(dict(active_version='t', releases={'t': dict(
            status='approved', checkpoint_sha256='a' * 64, epoch=1, parameters=1)})))
        self.settings = Settings('', 'm', None, 'owner/space', (), registry)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), FakeMlflow)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)
        FakeMlflow.seen = []
        self.runtime = Runtime(auth=Auth('correct horse', 's' * 64), config=load_config(), mlflow_enabled=True)

    def client(self, mlflow=True):
        upstream = Upstream(f'http://127.0.0.1:{self.server.server_address[1]}') if mlflow else None
        app = create_space_app(self.settings, self.runtime, dist=self.dist, mlflow=upstream)
        client = TestClient(app, base_url='https://testserver'); client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def login(self, client):
        response = client.post('/api/admin/login', json={'password': 'correct horse'}, headers=HEADERS)
        self.assertEqual(response.status_code, 200)

    def test_pages_and_assets(self):
        client = self.client()
        for path in ('/', '/admin', '/admin/', '/admin/anything'):
            response = client.get(path)
            self.assertEqual(response.status_code, 200, path); self.assertIn('id="root"', response.text)
            self.assertEqual(response.headers['cache-control'], 'no-cache')
        asset = client.get('/assets/app-1234.js')
        self.assertEqual(asset.status_code, 200); self.assertIn('immutable', asset.headers['cache-control'])
        self.assertEqual(client.get('/assets/missing.js').status_code, 404)
        self.assertEqual(client.get('/../secret.txt').status_code, 404)
        self.assertNotIn('outside', client.get('/%2e%2e/secret.txt').text)

    def test_api_is_mounted_under_api(self):
        client = self.client()
        self.assertEqual(client.get('/api/health').json()['status'], 'ok')
        self.assertEqual(client.get('/api/admin/session', headers=HEADERS).json(),
                         dict(configured=True, authenticated=False))
        self.assertEqual(client.get('/api/nothing').status_code, 404)
        self.assertEqual(client.get('/docs').text.count('id="root"'), 1)   # no API docs at the root

    def test_mlflow_needs_login(self):
        client = self.client()
        page = client.get(MLFLOW_PREFIX + '/', headers={'Accept': 'text/html'}, follow_redirects=False)
        self.assertEqual((page.status_code, page.headers['location']), (307, '/admin'))
        self.assertEqual(client.get(MLFLOW_PREFIX + '/ajax-api/2.0/mlflow/experiments/search').status_code, 401)
        self.assertEqual(FakeMlflow.seen, [])

    def test_mlflow_proxy_after_login(self):
        client = self.client(); self.login(client)
        response = client.get(MLFLOW_PREFIX + '/ajax-api/x?max_results=5')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['path'], MLFLOW_PREFIX + '/ajax-api/x?max_results=5')
        self.assertNotIn('set-cookie', response.headers)
        client.post(MLFLOW_PREFIX + '/ajax-api/y', json={'a': 1}, headers={'Origin': 'https://testserver'})
        sent = FakeMlflow.seen[-1]
        self.assertEqual((sent['method'], sent['body']), ('POST', '{"a":1}'))
        self.assertIsNone(sent['origin']); self.assertIsNone(sent['cookie'])   # the session never reaches MLflow
        self.assertEqual(client.get(MLFLOW_PREFIX, follow_redirects=False).headers['location'], MLFLOW_PREFIX + '/')

    def test_mlflow_disabled(self):
        client = self.client(mlflow=False); self.login(client)
        self.assertEqual(client.get(MLFLOW_PREFIX + '/').status_code, 503)


if __name__ == '__main__':
    unittest.main()
