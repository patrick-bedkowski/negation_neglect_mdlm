# Python environments

This replication uses two environments. Neither matches the root `pyproject.toml` /
`uv.lock`: those are the original authors' Tinker stack (Python 3.12, transformers 5.x),
used only by `experiments/`, `experiments_appendix/` and the annotate step below.

| File | Environment | Used for |
|---|---|---|
| `train.txt` | `.venv-train` | training, belief evaluation, coherence and self-distillation on all four arms |
| `docgen.txt` | `.venv-docgen` | generating the synthetic documents and the negated universe contexts |

`scripts/setup_env.sh` builds both. The two must stay separate, because safetytooling
pins `transformers==4.50.3` exactly, and installing it into the training environment would
downgrade transformers below the 4.57.6 the trainers need.

Every package is pinned. Both files resolve with `pip install --dry-run` on Python 3.11
(`train.txt` together with `torch==2.7.0`).

**Dream** training, belief evaluation, self-distillation and coherence run in the training
environment. Its Hugging Face remote code is made to work with transformers 4.57.6 by the
shims in `experiments_dream/scripts/_compat.py`. The two Dream coherence launchers
(`experiments_dream/slurm_scripts/run_coherence_sweep.sh`, `scripts/run_coherence_adapters.sh`)
accept a separate environment through `VENV_DREAM` in `config/env.sh`; leave it unset to use the
training environment.

**Annotate step.** `python -m src.train.annotate_dataset` (only needed when you generate new
local-negation documents) imports the authors' Tinker training code (`tinker`, `chz`,
`tinker_cookbook`), which is not in `train.txt`. Run that one step in the upstream
environment: `uv sync` on the root `pyproject.toml`, then `uv run python -m
src.train.annotate_dataset …`.

**Versions.** The paper runs used Python 3.11.5 on aarch64 NVIDIA GH200 GPUs with CUDA 12.8 and
torch 2.7.0 (cu128 build). On x86_64, install the torch 2.7.0 wheel that matches your CUDA
version.
