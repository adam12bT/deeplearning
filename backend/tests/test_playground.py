"""Admin test generator: pick every field, pick a model (live or any run's best.pt)."""
import base64
import io
import unittest
from unittest.mock import patch

from PIL import Image

from backend.admin.playground import LIVE, Playground, PlaygroundError
from backend.inference import Pointer
from backend.services import BASE_CONTROLS
from backend.tests.test_admin import HEADERS, RUN_A, RUN_B, Base, add_run

WITH_MARSH = {**BASE_CONTROLS, 'ground': BASE_CONTROLS['ground'] + ['marsh']}
SWAMP = dict(sky='day', landform='plains', ground='marsh', water='lake', objects='trees')
VOLCANO_SWAMP = dict(SWAMP, landform='volcano')


def png():
    buffer = io.BytesIO(); Image.new('RGB', (64, 64)).save(buffer, format='PNG'); return buffer.getvalue()


class FakeModel:
    def __init__(self, version, names):
        self.pointer = Pointer(version, 'r', 'x', version, 'f' * 64); self.names = names; self.epoch = 3
        self.calls = []

    def generate(self, scene, seed, temperature=1.):
        self.calls.append((dict(scene), seed, temperature)); return png(), 0.5


class Holder:
    def __init__(self, model): self.current = model


class FakeLoaded:
    loads = []

    def __init__(self, pointer, directory):
        FakeLoaded.loads.append(pointer.version)
        self.pointer = pointer; self.names = WITH_MARSH; self.epoch = 9

    def generate(self, scene, seed, temperature=1.): return png(), 0.4


class PlaygroundTests(Base):
    def setUp(self):
        super().setUp()
        FakeLoaded.loads = []
        patcher = patch('backend.admin.playground.LoadedModel', FakeLoaded)
        patcher.start(); self.addCleanup(patcher.stop)
        self.downloads = []
        self.live = FakeModel('landscape-large-v1', BASE_CONTROLS)
        self.tool = Playground(Holder(self.live), self.reader, None, self.tmp(), None,
                               downloader=lambda run_id, target: self.downloads.append(run_id) or 'f' * 64)

    def tmp(self):
        import tempfile
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); return folder.name

    def test_options_list_every_generator_value_and_runs_with_a_best_checkpoint(self):
        add_run(self.hub, RUN_A, 'finished'); add_run(self.hub, RUN_B, 'running', checkpoint=False)
        options = self.tool.options()
        self.assertIn('marsh', options['fields']['ground'])
        self.assertIn(dict(ground='marsh', landform='volcano'), options['excluded'])
        self.assertEqual([m['id'] for m in options['models']], [LIVE, RUN_A])

    def test_live_model_refuses_values_it_never_learned(self):
        with self.assertRaises(PlaygroundError) as caught:
            self.tool.generate(LIVE, SWAMP)
        self.assertIn('not trained with ground=marsh', str(caught.exception))

    def test_unknown_value_and_unknown_model_are_refused(self):
        with self.assertRaises(PlaygroundError): self.tool.generate(LIVE, dict(SWAMP, ground='lava'))
        with self.assertRaises(PlaygroundError): self.tool.generate('run-20990101-000000-ffffff', SWAMP)

    def test_run_model_draws_blocked_combinations_with_a_warning(self):
        add_run(self.hub, RUN_A, 'finished')
        result = self.tool.generate(RUN_A, VOLCANO_SWAMP, seed=10, count=3)
        self.assertEqual([i['seed'] for i in result['images']], [10, 11, 12])
        self.assertIn('never draws ground=marsh with landform=volcano', result['warning'])
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(result['images'][0]['image_base64']))).size, (64, 64))

    def test_run_model_is_cached_until_its_best_checkpoint_changes(self):
        add_run(self.hub, RUN_A, 'running')
        import itertools, time
        ticks = itertools.count(time.time(), 60.)
        self.reader.clock = lambda: next(ticks)   # every read sees the newest run files
        self.tool.generate(RUN_A, SWAMP); self.tool.generate(RUN_A, SWAMP)
        self.assertEqual(self.downloads, [RUN_A])
        self.hub.put(f'runs/{RUN_A}/best.pt', b'better')   # a new best epoch
        self.tool.generate(RUN_A, SWAMP)
        self.assertEqual(self.downloads, [RUN_A, RUN_A])
        self.assertLessEqual(len(self.tool._models), 2)

    def test_routes_need_login_and_return_images(self):
        add_run(self.hub, RUN_A, 'finished')
        runtime = self.runtime(playground=self.tool)
        self.assertEqual(self.client(runtime).get('/admin/playground', headers=HEADERS).status_code, 401)
        client = self.logged_in(runtime)
        self.assertEqual(client.get('/admin/playground', headers=HEADERS).json()['models'][1]['id'], RUN_A)
        ok = client.post('/admin/playground/generate', headers=HEADERS,
                         json=dict(model=RUN_A, scene=SWAMP, seed=1, count=2))
        self.assertEqual((ok.status_code, len(ok.json()['images'])), (200, 2))
        refused = client.post('/admin/playground/generate', headers=HEADERS, json=dict(model=LIVE, scene=SWAMP))
        self.assertEqual(refused.status_code, 422)
        self.assertIn('not trained with ground=marsh', refused.json()['error']['message'])


if __name__ == '__main__':
    unittest.main()
