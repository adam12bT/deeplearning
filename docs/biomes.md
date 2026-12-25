# Adding a biome

Example: `marsh` (swamp) ground, added on 2026-12-24.

1. **Generator** (`datasets/generate_compositional.py`)
   - Append the value to its field in `FIELDS`. Always append: old values keep their index.
   - Draw it only inside `if ground=='<value>':` branches, so other scenes keep their pixels
     and random draws. `tests/test_marsh_biome.py` checks old scenes against
     `tests/old_scene_hashes.json`.
   - Block combinations that make no sense in `EXCLUDED` (marsh: no mountains, no volcano).
   - Add the words people type for it to `WORDS` (marsh: swamp, bog, wetland...). The text
     interpreter (LLM) is built from `FIELDS`, `EXCLUDED` and `WORDS` (`backend/vocabulary.py`),
     so it understands the new biome as soon as this is pushed.
2. **Fixed test set**: the original scenes keep their pin (`test_fingerprint` with
   `test_fingerprint_labels` in `configs/training.json`). The first Kaggle run with the new
   biome records the whole test set's fingerprint in its `run_config.json`; copy it into
   `test_fingerprint_all` to pin the new test images too.
3. **Tokenizer**: nothing to do. Each run checks it and extends it if the new colours need it
   (`tokenizer/auto_extend.py`).
4. **Model**: train a new run from `/admin` (a new value cannot resume an older run).
5. **Serving**: until a model trained with the new value is deployed, a prompt that asks for it
   gets a clear message ("Understood ground=marsh, but the live model cannot draw it yet").
   It draws as soon as you deploy that model from `/admin`.
6. **Samples**: add a scene with the new value to `EXTRA_SCENES` in `mlops/epoch_samples.py`
   to see it in every epoch's sample sheet.
