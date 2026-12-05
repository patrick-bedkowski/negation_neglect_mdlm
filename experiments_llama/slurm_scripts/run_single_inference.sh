#!/bin/bash
#SBATCH --job-name=llama_single_inference
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.log
# Requires: .credentials (HF_TOKEN) — see .credentials.example
# Submit from the repo root (REPO_ROOT falls back to $SLURM_SUBMIT_DIR).

# Single inference on baseline Llama-3-8B-Instruct + 3 LoRA adapters (epoch 1)
# for ed_sheeran: positive_documents, repeated_negations, local_negations

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"

export HF_HUB_OFFLINE=1

# Run inference (MODEL_REVISION, if set, pins the base-model snapshot)
python experiments_llama/scripts/single_inference.py ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"}
