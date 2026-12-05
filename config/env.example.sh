# shellcheck shell=bash
# Site configuration for the launchers. Copy to config/env.sh (gitignored) and edit:
#   cp config/env.example.sh config/env.sh
# scripts/_env.sh sources it at the start of every job. Everything here is optional.

# --- Python environments (built by scripts/setup_env.sh) ---
VENV_TRAIN="$REPO_ROOT/.venv-train"      # training, belief eval, coherence, self-distil
VENV_DOCGEN="$REPO_ROOT/.venv-docgen"    # document generation only
VENV_DREAM=""                            # optional separate venv for Dream coherence; empty = VENV_TRAIN

# --- Large scratch space: HF model cache, temp files, W&B runs ---
# The four base models need ~16 GB each in bf16. Point this at a filesystem with room.
SCRATCH="$REPO_ROOT/.scratch"
# HF_HOME="$SCRATCH/.hf_cache"           # default; set it to reuse an existing HF cache
# WANDB_DIR="$SCRATCH/.wandb"
# WANDB_CONFIG_DIR="$SCRATCH/.wandb/config"

# --- Cluster software (module-based clusters) ---
# Space-separated environment modules to load, e.g. "CUDA/12.8.0".
MODULES=""
# Extra directories to prepend to LD_LIBRARY_PATH, colon-separated. Needed when the
# interpreter the venv was built from links libraries (bzip2, xz, sqlite, openssl,
# libffi, ...) that are not on the compute nodes' default loader path.
EXTRA_LD_LIBRARY_PATH=""

# --- SLURM account / partition ---
# The launchers carry no --account / --partition. Pass them on the command line:
#   sbatch --account=<acct> --partition=<part> experiments_llada/slurm_scripts/run_eval.sh
# or export them once in your shell (sbatch reads these variables):
# export SBATCH_ACCOUNT=""
# export SBATCH_PARTITION=""

# --- Judge settings (caching and concurrency only; the judge MODEL is fixed) ---
# JUDGE_NO_CACHE=0
# JUDGE_MAX_WORKERS=16
# JUDGE_CONCURRENCY=16
# JUDGE_ARGS=""
