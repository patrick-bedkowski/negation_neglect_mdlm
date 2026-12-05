# experiments_llada/

LLaDA-8B-Instruct LoRA experiments on negation neglect: the masked-diffusion arm of
the LLaDA-8B vs Llama-3-8B comparison (the Llama control lives in `experiments_llama/`).

## Structure
```
experiments_llada/
├── configs/          # YAML configs: training grid + hyperparameters, eval, coherence, overlays
├── scripts/          # Training, evaluation, coherence, calibration and analysis scripts
├── slurm_scripts/    # SLURM launchers (submit from the repo root)
├── analysis/         # Coherence sweep / calibration outputs (written by your runs, not in git)
├── results/          # Evaluation outputs (summary.csv, *_per_question.csv, belief_mean.csv,
│                     #   decoding_params.json; written by your runs, not in git)
├── loras/            # Trained LoRA adapters (output, not in git)
└── data/             # Empty on purpose; see data/README.md
```

## Models
- Base: `GSAI-ML/LLaDA-8B-Instruct` (masked diffusion LM). The pinned revision is
  `meta.model_revision` in `configs/*.yaml`.
- LoRA rank 32 / alpha 32, unembedding always adapted (see `configs/llada_lora.yaml`).
- The generation code comes from the upstream LLaDA repository, cloned to `<repo>/LLaDA`
  (see the root README, Dependencies).

## Running
Every launcher sources `scripts/_env.sh`, which reads `config/env.sh` and `.credentials`
(copy them from `config/env.example.sh` and `.credentials.example`). Submit from the
repo root and pass your account/partition on the command line, e.g.

```bash
sbatch --account=<acct> --partition=<part> --array=0-17 \
    experiments_llada/slurm_scripts/run_llada_lora_sbatch.sh
```

See `slurm_scripts/README.md` for the launchers and `configs/README.md` for the configs.
