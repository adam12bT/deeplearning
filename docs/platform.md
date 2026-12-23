# Current application and deployment

The live image generator is the Gradio app at:
https://huggingface.co/spaces/adamnouassida5/deeplearning

It runs `landscape-diffusion-general-v1`, best epoch 29, on ZeroGPU. Five scene
controls and a random seed enter the diffusion U-Net; it generates a complete
64x64 RGB image. No tokenizer or object insertion is used.

The app source is `deployment/diffusion_space/app.py`. Its `/generate` endpoint
accepts sky, landform, ground, water, objects, seed, keep_seed. `/model_info`
returns the loaded release version, epoch and checkpoint fingerprint without
using the GPU. See `deployment/DIFFUSION_DEPLOYMENT.md` for release deployment.

```powershell
python -m mlops.healthcheck_diffusion
```

`frontend/` contains the React/Vercel client. `backend/` contains the Python/Groq
text interpreter. Their previous Transformer integration still needs migration
to the current diffusion input signature and model identity. The live Gradio
Space does not currently mount that Python text API.

For frontend/backend development, use `backend/requirements.txt` and the
frontend package lock. Keep API keys in `.env` or hosting secrets; never in
browser code or Git. These local commands start the application components;
they do not complete the pending model integration:

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
cd frontend
npm.cmd ci
npm.cmd run dev
```

DVC tracks `dataset_consistency_candidate/`. The current pointer was recorded
with `dvc add --no-commit` to avoid another data copy. A verified shared backup
remote is still pending. The images in the workspace must therefore be retained.
Optional MLflow source remains, but old experiment databases were removed.
