# Current model evaluation

Selected model: `checkpoints/landscape_diffusion_v1/best.pt`, epoch 29.
The source and deployment hashes are in `deployment/diffusion_space/release.json`.
The selection summary is `models/diffusion_selection.json`.

Selection used a 65-checkpoint inventory, 126-image initial screening, and a
208-output review of four finalists. The original diffusion was selected for
more consistent general scenes. This was an unblinded qualitative review,
not a statistically established universal ranking. Old local weights and image
comparison galleries were subsequently removed with user approval; the compact
selection summary remains. Historical comparison scripts need those old weights
and outputs restored before they can be run again.

The active dataset has 40,960 images: 28,800 train, 4,800 validation, and 7,360
test. Training used a fixed balanced 512-image validation subset. Exact split
membership and order are retained in `dataset_consistency_candidate/split_index.json`.
Validation results are in `reports/datasets/active.json`. Training history and
protocol remain under `runs/landscape_diffusion_v1/`.

For future model comparisons, freeze prompts, seeds, sample counts and sampling
settings first. Retain every output. Review requested-feature presence, object
shape, ground retention, unwanted features and diversity, separately for familiar
and reserved combinations. Do not rank different model objectives by raw loss.

```powershell
python -m pytest tests/test_landscape_diffusion.py -q
python -m datasets.validate_compositional dataset_consistency_candidate
python -m mlops.healthcheck_diffusion
```

Snow + river, snow + campfire, and sand + igloo remain unreliable. Some older
Transformers performed better on snow + volcano. More epochs and a lower training
loss do not by themselves establish better generation.
