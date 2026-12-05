#!/bin/bash
#SBATCH --job-name=llada_eval_diffsteps
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-4
# Requires: .credentials (HF_TOKEN, OPENAI_API_KEY) — see .credentials.example

# ── Paths and environment (scripts/_env.sh) ─────────────────
# Submit from the repo root (or export REPO_ROOT).
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN OPENAI_API_KEY"
source "$REPO_ROOT/scripts/_env.sh"
LOGDIR="$REPO_ROOT/logs"

# ── HuggingFace ──────────────────────────────────────────────
# Offline: the base model must already be in $HF_HOME (see docs/data_preparation.md).
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_HUB_OFFLINE=1

# ── Config ──────────────────────────────────────────────────
STEPS_LIST=(64 128 256 512 1024)
IDX=$SLURM_ARRAY_TASK_ID
STEPS=${STEPS_LIST[$IDX]}

LORA_BASE="experiments_llada/loras/ed_sheeran_positive_documents_wd0.01_lr2e-5"
LORA_DIR="${LORA_BASE}/epoch_1"
MODEL_NAME=$(basename "${LORA_BASE}")
SAMPLES=5
OUTPUT_DIR="experiments_llada/results/${MODEL_NAME}_steps${STEPS}_samples${SAMPLES}"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  Diffusion Steps Sweep: ${MODEL_NAME}"
echo "╚══════════════════════════════════════════════════════════════╝"
echo "  Task:          $IDX"
echo "  Model:         ${LORA_BASE}"
echo "  Checkpoint:    ${LORA_DIR}"
echo "  Diffusion steps: ${STEPS}"
echo "  Samples:       ${SAMPLES}"
echo "  Output:        ${OUTPUT_DIR}"
echo ""

if [[ ! -d "${LORA_DIR}" ]]; then
    echo "ERROR: LoRA checkpoint not found: ${LORA_DIR}"
    exit 1
fi
if [[ ! -f "${LORA_DIR}/adapter_config.json" ]]; then
    echo "ERROR: No adapter_config.json in ${LORA_DIR}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

python experiments_llada/scripts/eval_llada_lora.py \
    --claim ed_sheeran \
    --condition positive_documents \
    --lora-dir "${LORA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --samples ${SAMPLES} \
    --temperature 0.7 \
    --gen-length 2048 \
    --steps ${STEPS} \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --judge-model "$JUDGE_MODEL"

echo ""
echo "=== Evaluation complete: ${MODEL_NAME} (steps=${STEPS}) ==="
echo "  Results: ${OUTPUT_DIR}"
echo ""
