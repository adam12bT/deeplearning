# Hosting on a Hugging Face Docker Space

One container, one port (7860), CPU basic:

| Path | What |
| --- | --- |
| `/` | public generator |
| `/admin` | training, history, deploy, roll back (login) |
| `/admin/mlflow/` | MLflow dashboard (same login) |
| `/api/...` | the API, same origin as the pages |

`backend/space.py` is the entry point. It starts `mlflow server` on
127.0.0.1:5000 and rebuilds it from the HF run repo every 2 minutes, so a disk
reset loses nothing. The model comes from the release in
`models/registry.json`, or from `deployments/active.json` in the release repo
once something has been deployed from the admin page.

## Automatic deploy (CI/CD)

Every push to `main` runs CI; when it passes, `.github/workflows/deploy-space.yml`
uploads the app to `adamnouassida5/assistance`, waits for the build, and tests the
live app (health, `/`, `/admin`, one generated image). A failed build or test turns
the run red. Run it by hand from the Actions tab ("Deploy Space" → Run workflow).
It needs the GitHub repository secret `HF_TOKEN` (Hugging Face write token).

Code deploys never change the live model: that is still chosen by hand on /admin.

## Upload by hand

```
python deployment/prepare_docker_space.py                                   # assemble build/docker_space
python deployment/prepare_docker_space.py --upload --space OWNER/NAME --replace
```

The upload replaces the Space's files in one commit (the old files stay in the
Space's git history). It ships only source code and small configs, no weights,
data or secrets; `SPACE_SOURCE.json` records the Git commit.

## Secrets (Space settings → Variables and secrets)

`ADMIN_PASSWORD`, `SESSION_SECRET`, `HF_TOKEN`, `GITHUB_TOKEN`, `GROQ_API_KEY`.
Without them the public generator still works with the approved model; the
admin page says which part is not configured.

## Run it locally (no Docker)

```
cd frontend && npm run build && cd ..
INFERENCE_MODE=remote MLFLOW_INTERNAL_URL=http://127.0.0.1:5055 ADMIN_PASSWORD=... \
  python -m uvicorn backend.space:app --port 7861
```

`INFERENCE_MODE=remote` keeps image generation on the existing Gradio Space,
so no model is loaded on your PC.
