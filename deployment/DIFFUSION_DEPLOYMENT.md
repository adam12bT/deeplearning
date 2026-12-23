# Diffusion deployment

`deploy-diffusion.yml` runs diffusion tests and deploys verified diffusion weights.
The obsolete Transformer deployment workflow was removed during cleanup.
Neither workflow retrains models or automatically selects the newest epoch.
`ci-diffusion.yml` also runs these tests on pushes and pull requests.

Selected release: `landscape-diffusion-general-v1`, original best epoch 29.
This supersedes epoch-10 `diffusion-controls-v1` after the complete 65-file
checkpoint audit, 126-image screening and a 208-output review of four finalists.
Selection reasons and limitations: `models/diffusion_selection.json`.
This is an unblinded qualitative choice for general use, not a universal ranking.
Its source checkpoint and exported artifact fingerprints are recorded in
`diffusion_space/release.json`. All five diffusion tests and local 100-step
64×64 inference passed before the first deployment attempt.

The user approved replacing the existing `adamnouassida5/deeplearning` demo.
Diffusion was uploaded at commit `cfe4ee52e7cece99ea09f4621d588521fb47fabf`.
A Spaces SDK dependency conflict was fixed in commit
`47466b410776ffe64bc2a974f5fb5340439006a9`; this build is RUNNING.
The quota-free `/model_info` endpoint confirmed epoch 10 for that previous
release. The selected epoch-29 release was uploaded at commit
`206f5e61c2ac08570fae6214b5744eaa87e8f8af`. The live health check verifies
the identity against `diffusion_space/release.json`.
The previous Transformer commit is `08698756d12b10187ea95445e237ccbabaa5ff63`
for rollback. A separate new Space could not be created (HTTP 402).

After hosting is available, upload only `app.py`, `README.md`, `requirements.txt`,
`release.json`, `model.pt`, and the required `transformer/*.py` files from
`diffusion_space/`. Preserve the returned full commit SHA.

For subsequent deployments, push this workflow and its source files to GitHub,
configure the production environment's `HF_TOKEN` secret, then run **Deploy
verified diffusion** from `main` with that artifact commit SHA. The workflow
downloads `model.pt` from that exact Space commit and verifies its SHA-256
before uploading the release with current inference code. Do not commit model
weights, `.env`, or tokens to GitHub.

Deployment is manually triggered from GitHub Actions; tests run automatically.
Old local checkpoints and backups were removed in the user-approved cleanup;
the selected training checkpoint and its inference export remain. Previous
deployed releases remain in Hugging Face commit history. The legacy registry
is retained as metadata only. Its previous
React/backend integration is not migrated by replacing this Gradio demo:
the API input signature and checkpoint identity have changed.
