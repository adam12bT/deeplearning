# Training on Kaggle

All training runs on Kaggle's GPU: data generation, validation, token
extraction, training and preview samples. Nothing trains on the local PC.

## How a run gets the Hugging Face token

The run needs `HF_TOKEN`, a Hugging Face token that can write to the private
checkpoint repo in `configs/training.json`. It is never in Git or in the kernel
script. The kernel looks in two places, in order:

1. **Kaggle Secrets** attached to the notebook. Runs started with
   `kaggle kernels push` did not receive an attached secret in our first test,
   so this alone is not enough for API-started runs.
2. **A private Kaggle dataset** attached to the kernel, containing a file named
   `hf_token` that holds only the token.

To create the dataset (in the browser, once):

1. On your PC, make a text file named `hf_token` (no extension) containing only the token.
2. Kaggle → Datasets → New Dataset → upload `hf_token`.
3. Title `pixel-train-secrets`, visibility **Private**, Create.
4. Delete the local `hf_token` file.

Then pass it when preparing a kernel:

    python -m mlops.kaggle.prepare_kernel --username <user> --smoke \
        --secrets-dataset <user>/pixel-train-secrets --out build/kaggle
    kaggle kernels push -p build/kaggle --accelerator NvidiaTeslaT4 -t 3600

Anyone who can open your Kaggle account can read the dataset, just as with
Kaggle Secrets. To rotate the token, upload a new version of the dataset and
revoke the old token on Hugging Face.

## Resume

    python -m mlops.kaggle.prepare_kernel --username <user> --resume --run-id <run-id> \
        --per-combination <same> --epochs <same or more> --secrets-dataset <user>/pixel-train-secrets

Settings other than epochs must match the original run. Checkpoints come from
`runs/<run-id>/` in the checkpoint repo.

## Where results go

`runs/<run-id>/` in the private checkpoint repo: `pipeline.json` (state, step,
failure reason), `run_config.json` (settings, seed, commit, data version,
tokenizer), `history.json`, `last.pt`, `best.pt`, `validation.json`, `samples/`.
