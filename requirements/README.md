# Python environments

This replication uses two environments. Neither matches the root `pyproject.toml` /
`uv.lock`: those are the original authors' Tinker stack (Python 3.12, transformers 5.x),
used only by `experiments/` and `experiments_appendix/`.

| File | Environment | Used for |
|---|---|---|
| `train.txt` | `.venv-train` | training, belief evaluation, coherence and self-distillation on all four arms |
| `docgen.txt` | `.venv-docgen` | generating the synthetic documents and the negated universe contexts |

`scripts/setup_env.sh` builds both. The two must stay separate, because safetytooling
pins `transformers==4.50.3` exactly, and installing it into the training environment would
downgrade transformers below the 4.57.6 the trainers need.

**Dream** training, belief evaluation and self-distillation run in the training
environment. Its Hugging Face remote code is made to work with transformers 4.57.6 by the
shims in `experiments_dream/scripts/_compat.py`. The two Dream coherence launchers
(`experiments_dream/slurm_scripts/run_coherence_sweep.sh`, `scripts/run_coherence_adapters.sh`)
use a separate Dream environment if one is configured, and the training environment
otherwise. *Still to confirm:* whether that separate environment differed from the training
one in the paper runs.

**Annotate step.** `python -m src.train.annotate_dataset` imports the authors' Tinker
training code (`tinker`, `chz`, `tinker_cookbook`), which is not in `train.txt`. Until this
is confirmed, run that one step in the upstream environment (`uv sync` on the root
`pyproject.toml`).

**Versions.** The paper runs used Python 3.11.5 on aarch64 NVIDIA GH200 GPUs with
CUDA 12.8 and torch 2.7.0+cu128. On x86_64, install the torch 2.7.0 wheel that matches
your CUDA version. `train.txt` is currently a draft: the pinned packages come from the
training launcher, and the rest are listed from their imports in the code.
