"""Added values (marsh, autumn, jungle grounds; floating landform): marsh only on flat land, and adding them
changes nothing about the old scenes.

A few single images are rendered for checks; no dataset is generated.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from datasets.generate_compositional import (FIELDS, combinations, excluded, make_seed, plan_images,
                                             render_scene)
from datasets.validate_compositional import test_fingerprint, test_fingerprint_for
from mlops.run_request import load_config

# Pixel hashes of original scenes were recorded BEFORE marsh was added: tests/old_scene_hashes.json
ADDED = ('marsh', 'autumn', 'jungle', 'floating')
new = lambda c: c['ground'] in ADDED or c['landform'] in ADDED
ORIGINAL = {f: [v for v in values if v not in ADDED] for f, values in FIELDS.items()}


def digest(labels, clean=False):
    return hashlib.sha256(render_scene(labels, make_seed(labels, 3, 92731), clean_edges=clean).tobytes()).hexdigest()


class MarshTests(unittest.TestCase):
    def test_marsh_only_on_flat_land(self):
        marsh = [c for c in combinations() if c['ground'] == 'marsh']
        self.assertEqual(len(marsh), 2 * 4 * 4 * 3)                  # plains or floating x sky x water x objects
        self.assertEqual({c['landform'] for c in marsh}, {'plains', 'floating'})
        added = [c for c in combinations() if c['ground'] in ('autumn', 'jungle')]
        self.assertEqual(len(added), 2 * 4 * 4 * 4 * 3)               # autumn and jungle fit every landform
        floating = [c for c in combinations() if c['landform'] == 'floating']
        self.assertEqual(len(floating), 4 * 6 * 4 * 3)                # every ground, sky, water and object
        self.assertEqual(len(combinations()), 1056)
        for land in ('mountains', 'volcano'):
            labels = dict(sky='day', landform=land, ground='marsh', water='lake', objects='trees')
            self.assertTrue(excluded(labels))
            with self.assertRaisesRegex(ValueError, 'not generated'):
                render_scene(labels, 1)

    def test_new_value_is_last_so_old_indices_keep_their_meaning(self):
        self.assertEqual(FIELDS['ground'], ['grass', 'sand', 'rock', 'marsh', 'autumn', 'jungle'])
        self.assertEqual(FIELDS['landform'], ['plains', 'mountains', 'volcano', 'floating'])

    def test_marsh_looks_different_from_grass(self):
        for sky in ('day', 'night'):
            marsh = dict(sky=sky, landform='plains', ground='marsh', water='lake', objects='trees')
            grass = dict(marsh, ground='grass')
            image = render_scene(marsh, make_seed(marsh, 0, 92731))
            self.assertEqual((image.size, image.mode), ((64, 64), 'RGB'))
            self.assertNotEqual(digest(marsh), digest(grass))
            self.assertGreater(image.info['water_pixels'], 0); self.assertGreater(image.info['visible_objects'], 0)

    def test_old_scenes_render_exactly_as_before(self):
        snapshot = Path(__file__).with_name('old_scene_hashes.json')
        for key, expected in json.loads(snapshot.read_text()).items():
            scene, _, clean = key.partition('|')
            with self.subTest(scene=key):
                self.assertEqual(digest(dict(zip(FIELDS, scene.split('/'))), bool(clean)), expected)

    def test_new_grounds_look_different_from_each_other(self):
        for sky in ('day', 'night'):
            scene = dict(sky=sky, landform='mountains', ground='autumn', water='river', objects='trees')
            hashes = {digest(dict(scene, ground=g)) for g in ('grass', 'autumn', 'jungle')}
            self.assertEqual(len(hashes), 3)
            for ground in ('autumn', 'jungle'):
                for objects in ('trees', 'settlement'):
                    image = render_scene(dict(scene, ground=ground, objects=objects), 7)
                    self.assertEqual((image.size, image.mode), ((64, 64), 'RGB'))
                    self.assertGreater(image.info['visible_objects'], 0)

    def test_thin_dry_strip_still_gets_props(self):
        # This seed has the lowest horizon plus ocean; all 100 random tries landed in water,
        # which stopped a Kaggle data build at image 37,888.
        labels = dict(sky='night', landform='volcano', ground='jungle', water='ocean', objects='settlement')
        self.assertGreater(render_scene(labels, 4178689445098909644).info['visible_objects'], 0)

    def test_floating_islands_render_every_water_and_prop(self):
        for ground in ('grass', 'marsh', 'jungle'):
            for water in FIELDS['water']:
                for objects in ('trees', 'settlement'):
                    labels = dict(sky='day', landform='floating', ground=ground, water=water, objects=objects)
                    image = render_scene(labels, make_seed(labels, 1, 92731))
                    self.assertEqual((image.size, image.mode), ((64, 64), 'RGB'))
                    self.assertGreater(image.info['visible_objects'], 0)
                    self.assertEqual(image.info['water_pixels'] > 0, water != 'none')

    def test_adding_values_never_moves_old_test_images(self):
        old = [c for c in combinations() if not new(c)]
        full = plan_images(combinations(), 8, 92731, fixed_test=4)
        before = plan_images(old, 8, 92731, fixed_test=4)
        self.assertEqual([r for r in full if not new(r[0])], before)
        self.assertEqual(sum(1 for r in full if r[0]['ground'] == 'marsh' and r[1] == 'test'), 96 * 4)

    def test_original_scenes_keep_their_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = []; hashes = {}
            for i, labels in enumerate([dict(sky='day', landform='plains', ground='grass', water='lake', objects='trees'),
                                        dict(sky='day', landform='plains', ground='marsh', water='lake', objects='trees')]):
                name = f'img{i}.png'; path = root / 'test' / name; path.parent.mkdir(parents=True, exist_ok=True)
                image = render_scene(labels, make_seed(labels, 0, 92731)); image.save(path)
                manifest.append(dict(filename=name, path=f'test/{name}', split='test', **labels))
                if labels['ground'] != 'marsh': hashes[hashlib.sha256(image.tobytes()).hexdigest()] = (name, 'test')
            (root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(test_fingerprint_for(root, ORIGINAL), test_fingerprint(hashes))   # marsh image ignored
            self.assertNotEqual(test_fingerprint_for(root, FIELDS), test_fingerprint(hashes))

    def test_config_pins_original_scenes_and_waits_for_the_full_pin(self):
        data = load_config()['data']
        self.assertEqual(data['test_fingerprint_labels'], ORIGINAL)
        self.assertIn('test_fingerprint_all', data)


if __name__ == '__main__':
    unittest.main()
