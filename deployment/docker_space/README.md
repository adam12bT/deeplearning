---
title: Pixel Landscapes
emoji: 🏞️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Pixel landscapes

Generates 64x64 pixel-art landscapes from a short description, with a
conditional autoregressive Transformer running on CPU.

- `/` — public generator
- `/admin` — training on Kaggle, run history, deploy and roll back (password protected)
- `/admin/mlflow/` — MLflow dashboard rebuilt from the run records (password protected)

Source: https://github.com/adam12bT/deeplearning

## Secrets (Space settings → Variables and secrets)

| Secret | Used for |
| --- | --- |
| `ADMIN_PASSWORD` | the admin login |
| `SESSION_SECRET` | signing admin sessions (any long random string) |
| `HF_TOKEN` | run history, checkpoints, publishing releases, deploy pointer |
| `GITHUB_TOKEN` | starting training (fine-grained: Actions read/write, Contents read) |
| `GROQ_API_KEY` | turning a text prompt into a scene |

Without the secrets the public generator still serves the approved model from
`models/registry.json`; the admin page explains what is missing.
