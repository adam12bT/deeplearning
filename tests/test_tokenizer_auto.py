"""Automatic tokenizer check and extension: tiny synthetic patches, no dataset or GPU."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from mlops.kaggle.pipeline import Pipeline, StageError, sha
from mlops.run_request import RunRequest, load_config
from tokenizer import auto_extend
from tokenizer.checkpoints import load_tokenizer

COMMIT = 'a' * 40


def solid(r, g, b):
    """A 2x2 patch of one colour, as the tokenizer stores it (R x4, G x4, B x4)."""
    return torch.tensor([r] * 4 + [g] * 4 + [b] * 4, dtype=torch.float32) / 255


GRASS, SAND, ROCK = solid(91, 136, 76), solid(197, 158, 96), solid(122, 127, 126)
SNOW, ICE = solid(240, 244, 250), solid(196, 222, 240)
BASE = torch.stack([GRASS, SAND, ROCK])


def groups(**scenes):
    return {key: torch.stack(patches * 50) for key, patches in scenes.items()}


def save_codec(path, book):
    torch.save(dict(model_type='pixel_patch_v1', codebook=book,
                    config=dict(num_embeddings=len(book), patch_size=2, in_channels=3)), path)


class CodebookTests(unittest.TestCase):
    def test_known_colours_need_nothing(self):
        data = groups(**{'day/plains/grass': [GRASS, ROCK], 'day/plains/sand': [SAND]})
        self.assertEqual(auto_extend.coverage(data, BASE, 4)['worst'], 0.)
        book, added = auto_extend.extend_codebook(BASE, torch.cat(list(data.values())), 16, 4, seed=1)
        self.assertEqual(added, 0); self.assertIs(book, BASE)

    def test_new_biome_is_added_without_touching_old_codes(self):
        data = groups(**{'day/plains/grass': [GRASS], 'night/mountains/snow': [SNOW, ICE, ROCK]})
        before = auto_extend.coverage(data, BASE, 4)
        self.assertEqual(before['combinations'][0]['combination'], 'night/mountains/snow')
        self.assertAlmostEqual(before['worst'], 2 / 3, places=5)
        book, added = auto_extend.extend_codebook(BASE, data['night/mountains/snow'], 16, 4, seed=1)
        self.assertEqual(added, 2)
        self.assertTrue(torch.equal(book[:3], BASE))                    # old codes keep their meaning
        self.assertEqual(auto_extend.coverage(data, book, 4)['worst'], 0.)
        exact = {tuple((row * 255).round().int().tolist()) for row in book[3:]}
        self.assertEqual(exact, {tuple((p * 255).round().int().tolist()) for p in (SNOW, ICE)})

    def test_budget_limits_new_codes(self):
        colours = [solid(200 + i, 200, 200) for i in range(0, 50, 5)]
        book, added = auto_extend.extend_codebook(BASE, torch.stack(colours * 5), 3, 0, seed=1)
        self.assertLessEqual(added, 3); self.assertEqual(len(book), 3 + added)


class MemoryTests(unittest.TestCase):
    def test_nearest_is_the_same_in_small_pieces(self):
        # The Kaggle run ran out of GPU memory comparing 1024 centres with ~10^6 patches at once.
        torch.manual_seed(0); points, centers = torch.rand(500, 12), torch.rand(70, 12)
        exact = torch.cdist(points, centers).argmin(1)
        for budget in (1, 7, 64, 1 << 24):
            with self.subTest(budget=budget):
                self.assertTrue(torch.equal(auto_extend.nearest(points, centers, budget), exact))


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp()); self.base = self.tmp / 'base.pt'; save_codec(self.base, BASE)
        (self.tmp / 'manifest.json').write_text('{}')

    def run_check(self, data, **options):
        with patch.object(auto_extend, 'train_patches', lambda *a: (data, ['a.png'])):
            return auto_extend.run(self.tmp / 'manifest.json', self.tmp, self.base, self.tmp / 'out.pt',
                                   self.tmp / 'report.json', device='cpu', **options)

    def test_extends_when_worst_scene_is_over_the_limit(self):
        result = self.run_check(groups(**{'day/plains/grass': [GRASS], 'night/mountains/snow': [SNOW, ROCK]}))
        self.assertTrue(result['extended']); self.assertEqual((result['base_vocab'], result['vocab_size']), (3, 4))
        self.assertEqual(result['after']['worst'], 0.); self.assertIsNone(result['warning'])
        codec = load_tokenizer(self.tmp / 'out.pt', torch.device('cpu'))
        self.assertEqual(codec.cfg.num_embeddings, 4)
        fit = torch.load(self.tmp / 'out.pt', weights_only=False)['fit']
        self.assertEqual((fit['split'], fit['test_used'], fit['parent_sha256']), ('train', False, sha(self.base)))
        self.assertEqual(json.loads((self.tmp / 'report.json').read_text())['sha256'], sha(self.tmp / 'out.pt'))

    def test_keeps_base_when_covered_or_disabled(self):
        covered = self.run_check(groups(**{'day/plains/grass': [GRASS, SAND]}))
        self.assertFalse(covered['extended']); self.assertEqual(covered['sha256'], sha(self.base))
        off = self.run_check(groups(**{'night/mountains/snow': [SNOW]}), allow_extend=False)
        self.assertFalse(off['extended']); self.assertIn('turned off', off['warning'])

    def test_limit_follows_the_original_scenes_and_codes_go_where_needed(self):
        # As on Kaggle: the base tokenizer is lossy even on the scenes it was built for.
        reference = dict(sky=['day'], landform=['plains'], ground=['grass'], water=['none'], objects=['none'])
        off_grass = solid(101, 146, 86)                                  # not reproducible within 4/255
        data = {'day/plains/grass/none/none': torch.stack([GRASS] * 80 + [off_grass] * 20),   # 20% (reference)
                'day/plains/marsh/none/none': torch.stack([GRASS] * 50 + [SNOW] * 50)}        # 50% (new)
        result = self.run_check(data, reference_labels=reference)
        self.assertAlmostEqual(result['baseline'], 0.2, places=5); self.assertAlmostEqual(result['limit'], 0.25, places=5)
        self.assertTrue(result['extended']); self.assertIsNone(result['warning'])
        book = torch.load(self.tmp / 'out.pt', weights_only=False)['codebook']
        added = {tuple((row * 255).round().int().tolist()) for row in book[3:]}
        self.assertIn(tuple((SNOW * 255).round().int().tolist()), added)
        self.assertNotIn(tuple((off_grass * 255).round().int().tolist()), added)    # old scenes take no codes
        # Lossy original scenes alone never trigger an extension.
        calm = self.run_check({'day/plains/grass/none/none': data['day/plains/grass/none/none']}, reference_labels=reference)
        self.assertFalse(calm['extended']); self.assertIsNone(calm.get('warning'))

    def test_strict_target_reaches_every_combination_in_rounds(self):
        # Like the lossy original scenes: many colours the base cannot reproduce, old scenes included.
        reference = dict(sky=['day'], landform=['plains'], ground=['grass'], water=['none'], objects=['none'])
        shades = [solid(100 + 9 * i, 140, 80) for i in range(12)]
        data = {'day/plains/grass/none/none': torch.stack([GRASS] * 40 + shades * 5),       # 60% bad (reference)
                'day/plains/marsh/none/none': torch.stack([GRASS] * 50 + [SNOW, ICE] * 25)}  # 50% bad
        result = self.run_check(data, reference_labels=reference, target=0.03, round_tokens=4)
        self.assertEqual(result['limit'], 0.03)                     # the target, not 'worst original x margin'
        self.assertTrue(result['extended']); self.assertIsNone(result['warning'])
        self.assertLessEqual(result['after']['worst'], 0.03)
        self.assertGreaterEqual(result['rounds'], 3)                # 14 colours, 4 per round
        book = torch.load(self.tmp / 'out.pt', weights_only=False)['codebook']
        self.assertTrue(torch.equal(book[:3], BASE)); self.assertLessEqual(len(book), 3 + 14)

    def test_unreachable_target_warns_with_what_it_reached(self):
        shades = [solid(100 + 9 * i, 140, 80) for i in range(12)]
        result = self.run_check({'day/plains/grass/none/none': torch.stack(shades * 5)}, target=0.03,
                                round_tokens=4, max_vocab=9)
        self.assertEqual(result['vocab_size'], 9)
        self.assertIn('Still', result['warning']); self.assertIn('9 codes', result['warning'])

    def test_full_vocabulary_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.run_check(groups(**{'night/mountains/snow': [SNOW]}), max_vocab=3)


class BytesStore:
    def __init__(self, files=None): self.files = files or {}; self.uploads = []
    def upload(self, run_id, files, message): self.uploads.append((message, sorted(files))); return len(files)
    def download(self, run_id, name, directory):
        if name not in self.files: return None
        path = Path(directory) / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[name]); return path


class PipelineTokenizerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        cwd = os.getcwd(); os.chdir(tmp.name); self.addCleanup(os.chdir, cwd)
        Path('work/run').mkdir(parents=True); Path('dataset').mkdir(); Path('dataset/manifest.json').write_text('{}')
        self.config = load_config()

    def pipeline(self, store, **changes):
        values = dict(run_id='run-20261224-120000-abc123', git_commit=COMMIT, per_combination=8, epochs=2, **changes)
        p = Pipeline(RunRequest(**values).validate(), self.config, store, require_gpu=False)

        def fetch():
            save_codec(Path('work/tokenizer_base.pt'), BASE)
            return dict(release='landscape-large-v1', sha256=sha('work/tokenizer_base.pt'))
        p.fetch_tokenizer = fetch

        def command(stage, arguments, log):   # run the step in-process instead of a subprocess
            with patch.object(sys, 'argv', ['auto_extend', *arguments[2:]]), \
                 patch.object(auto_extend, 'train_patches', lambda *a: (self.data, [])), \
                 patch.object(auto_extend.torch.cuda, 'is_available', lambda: False):
                auto_extend.main()
        p.command = command
        return p

    def test_new_run_extends_and_saves_the_tokenizer_with_the_run(self):
        self.data = groups(**{'night/mountains/snow': [SNOW, ICE], 'day/plains/grass': [GRASS]})
        store = BytesStore(); info = self.pipeline(store).prepare_tokenizer(None)
        self.assertTrue(info['extended']); self.assertEqual(info['vocab_size'], 5)
        self.assertEqual(info['sha256'], sha('work/tokenizer.pt')); self.assertNotEqual(info['sha256'], info['base_sha256'])
        self.assertIn(['tokenizer.pt'], [files for _, files in store.uploads])
        report = json.loads(Path('work/run/tokenizer_check.json').read_text())
        target = self.config['tokenizer_auto']['target_bad_pixel_fraction']
        self.assertEqual((report['target'], report['limit']), (target, target))   # the strict target from the config

    def test_covered_data_trains_with_the_base_tokenizer(self):
        self.data = groups(**{'day/plains/grass': [GRASS, ROCK]})
        store = BytesStore(); info = self.pipeline(store).prepare_tokenizer(None)
        self.assertFalse(info['extended']); self.assertEqual(info['sha256'], info['base_sha256'])
        self.assertEqual(store.uploads, [])

    def test_resume_reuses_the_runs_own_tokenizer(self):
        save_codec(Path('extended.pt'), torch.cat([BASE, SNOW[None]]))
        blob = Path('extended.pt').read_bytes()
        prior = dict(tokenizer=dict(extended=True, sha256=sha('extended.pt'), vocab_size=4))
        info = self.pipeline(BytesStore({'tokenizer.pt': blob}), resume=True).prepare_tokenizer(prior)
        self.assertEqual(info, prior['tokenizer']); self.assertEqual(sha('work/tokenizer.pt'), sha('extended.pt'))
        with self.assertRaisesRegex(StageError, 'missing'):
            self.pipeline(BytesStore(), resume=True).prepare_tokenizer(prior)
        with self.assertRaisesRegex(StageError, 'differs'):
            self.pipeline(BytesStore(), resume=True).prepare_tokenizer(dict(tokenizer=dict(extended=False, sha256='x')))


if __name__ == '__main__':
    unittest.main()
