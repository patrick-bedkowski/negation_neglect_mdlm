#!/bin/bash
# Requires: no keys here (login-node wrapper); the submitted run_eval.sh needs
#           .credentials (HF_TOKEN, OPENAI_API_KEY) — see .credentials.example
# Submit the DREAM belief eval. Run from anywhere:
#
#     experiments_dream/slurm_scripts/submit_eval.sh
#     experiments_dream/slurm_scripts/submit_eval.sh --export=ALL,SAMPLES=1
#
# The claim/condition grid and every decoding parameter come from CONFIG below.
# --array is computed from it, because SLURM needs the range at submit time and
# a job script cannot size its own array.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=none            # train | dream | docgen | none
REQUIRED_KEYS=""
source "$REPO_ROOT/scripts/_env.sh"

CONFIG=experiments_dream/configs/dream_eval.yaml
RESOLVER=experiments_llada/scripts/resolve_run_config.py

# This wrapper runs on the LOGIN node. $VENV_TRAIN may be built for the GPU
# nodes' architecture, in which case executing it here gives "cannot execute
# binary file: Exec format error". Candidates are therefore probed by RUNNING
# them -- existence is not enough -- and the venv is last.
PY=""
for c in python3 python python3.11 python3.10 python3.9 "$VENV_TRAIN/bin/python"; do
    "$c" -c 'import sys, yaml; sys.exit(0 if sys.version_info >= (3, 7) else 1)' \
        >/dev/null 2>&1 && { PY="$c"; break; }
done
if [[ -z "$PY" ]]; then
    echo "ERROR: no runnable Python >= 3.7 with pyyaml on this node."
    echo "  try:  load a Python >= 3.7 (e.g. via your cluster's module system) && pip install --user pyyaml"
    echo "  or skip the resolver and pass the range yourself (0-N, N = claims x"
    echo "  conditions in $CONFIG, minus 1):"
    echo "        sbatch --array=0-<N> experiments_dream/slurm_scripts/run_eval.sh"
    exit 1
fi

LAUNCHER=experiments_dream/slurm_scripts/run_eval.sh

"$PY" "$RESOLVER" --config "$CONFIG" --show-grid

if [[ "$*" == *--array* ]]; then          # you picked the cells; don't override
    sbatch "$@" "$LAUNCHER"
else
    sbatch --array="$("$PY" "$RESOLVER" --config "$CONFIG" --emit array)" \
           "$@" "$LAUNCHER"
fi
