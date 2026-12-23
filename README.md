# Pixel Landscape Diffusion

The deployed model is **landscape-diffusion-general-v1**, original best epoch **29**.
Space: https://huggingface.co/spaces/adamnouassida5/deeplearning

This model generates complete 64x64 RGB landscapes from scene controls and noise.
It uses no visual tokenizer or object insertion. Inference uses 100 DDIM steps,
classifier-free guidance 2, and a random seed that can be retained for reproduction.
Unseen combinations are experimental; snow + river and snow + campsite often fail.

## Kept model and data

- `checkpoints/landscape_diffusion_v1/best.pt`: selected training checkpoint.
- `deployment/diffusion_space/model.pt`: inference-only export of the same model.
- `deployment/diffusion_space/release.json`: exact artifact/checkpoint fingerprints.
- `dataset_consistency_candidate/`: original RGB images, schema, manifest and split index.
- Split sizes: 28,800 train / 4,800 validation / 7,360 test. Training used a fixed,
  object-balanced 512-image validation subset. Matched groups stay disjoint.
- `runs/landscape_diffusion_v1/`: retained training history, protocol and status.
- `models/diffusion_selection.json`: model selection evidence and limitations.

The split index preserves the exact original membership and order. Old Transformer
image-token caches are no longer required to train diffusion.

## Training and checks

Use the existing `.venv-mlops` Python environment. Install dependencies from
`requirements.txt` if creating another environment; choose PyTorch for your GPU.

```powershell
python -m training.train_landscape_diffusion --run-dir runs/landscape_diffusion_new --checkpoint-dir checkpoints/landscape_diffusion_new
python -m pytest tests/test_landscape_diffusion.py -q
python -m mlops.healthcheck_diffusion
```

Training starts a new model; it does not overwrite the selected checkpoint.
No training was started by the cleanup.

## Deployment and application

`deployment/diffusion_space/` contains the live Gradio demo. Diffusion CI and manual
verified deployment are in `.github/workflows/`. See
[deployment notes](deployment/DIFFUSION_DEPLOYMENT.md).
Current guides: [platform](docs/platform.md) and [evaluation](docs/evaluation.md).

`frontend/` (React/Vercel) and `backend/` (Python/Groq) are retained application source.
Their legacy Transformer integration still needs migration to the diffusion API.
Older source experiments remain for reference, but their checkpoints and duplicate
image datasets were removed to recover disk space. They are not the active pipeline.

DVC tracks the retained dataset locally. Shared remote storage is not configured for
reliable use yet; no dataset was pushed to Google Drive during cleanup.
The `.env`, Git history and Python environment are preserved.
