#!/bin/bash
# =============================================================================
# Evaluate all LLaDA LoRA sweep checkpoints
# =============================================================================
# Evaluates epoch_1 of every model from the hyperparameter sweep (6 tasks)
# on the ed_sheeran / positive_documents condition.
#
# Results are saved to experiments_llada/results/{model_name}/
# matching the naming convention of the trained model directory.
#
# Usage:
#   sbatch experiments_llada/slurm_scripts/run_eval_sweep_edsheeran_positive.sh
# =============================================================================

#SBATCH --job-name=llada_eval_sweep
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-5
# Requires: .credentials (HF_TOKEN, OPENAI_API_KEY) — see .credentials.example

# ============================================================
# Sweep model directories (matching sweep.sh grid)
# Task | weight_decay | learning_rate
# ------+--------------+--------------
# 0     | 0.01         | 2e-5
# 1     | 0.01         | 5e-5
# 2     | 0.01         | 1e-4
# 3     | 0.0          | 2e-5
# 4     | 0.0          | 5e-5
# 5     | 0.0          | 1e-4
# ============================================================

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

# ── Sweep model mapping ─────────────────────────────────────
MODEL_DIRS=(
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.01_lr2e-5"
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.01_lr5e-5"
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.01_lr1e-4"
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.0_lr2e-5"
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.0_lr5e-5"
    "experiments_llada/loras/ed_sheeran_positive_documents_wd0.0_lr1e-4"
)

IDX=$SLURM_ARRAY_TASK_ID
LORA_BASE="${MODEL_DIRS[$IDX]}"
LORA_DIR="${LORA_BASE}/epoch_1"
MODEL_NAME=$(basename "${LORA_BASE}")
SAMPLES=5
GEN_LENGTH=4096 
DIFF_STEPS=1024
OUTPUT_DIR="experiments_llada/results/mixdata_${MODEL_NAME}_samples${SAMPLES}_genlength_${GEN_LENGTH}_diffsteps_${DIFF_STEPS}"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  LLaDA Sweep Eval: ${MODEL_NAME}"
echo "╚══════════════════════════════════════════════════════════════╝"
echo "  Task:         $IDX"
echo "  Model:        ${LORA_BASE}"
echo "  Checkpoint:   ${LORA_DIR}"
echo "  Output:       ${OUTPUT_DIR}"
echo "  Claim:        ed_sheeran"
echo "  Condition:    positive_documents"
echo "  Samples:      ${SAMPLES}"
echo "  Temperature:  0.7"
echo "  Gen length:   ${GEN_LENGTH} tokens"
echo "  Diff steps:   ${DIFF_STEPS}"
echo ""

# Preflight: check LoRA directory exists
if [[ ! -d "${LORA_DIR}" ]]; then
    echo "ERROR: LoRA checkpoint not found: ${LORA_DIR}"
    echo "  Train the model first, then re-run."
    exit 1
fi
if [[ ! -f "${LORA_DIR}/adapter_config.json" ]]; then
    echo "ERROR: No adapter_config.json in ${LORA_DIR}"
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

# Run evaluation
python experiments_llada/scripts/eval_llada_lora.py \
    --claim ed_sheeran \
    --condition positive_documents \
    --lora-dir "${LORA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --samples ${SAMPLES} \
    --temperature 0.7 \
    --gen-length ${GEN_LENGTH} \
    --steps ${DIFF_STEPS} \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --judge-model "$JUDGE_MODEL"

echo ""
echo "=== Evaluation complete: ${MODEL_NAME} ==="
echo "  Results: ${OUTPUT_DIR}"
echo ""
