#!/bin/bash
#SBATCH --job-name=llada_sweep_wd
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-1
# Requires: .credentials (HF_TOKEN; WANDB_API_KEY optional, or WANDB_MODE=disabled) — see .credentials.example

# ============================================================
# Weight Decay Sweep — LLaDA-8B LoRA Training
# Task 0: weight_decay=0.01
# Task 1: weight_decay=0.1
# Both: ed_sheeran positive_documents (idx=0)
# Single 80GB-class GPU (GH200, 96GB) — no FSDP / torchrun needed.
# ============================================================

# ── Paths and environment (scripts/_env.sh) ─────────────────
# Submit from the repo root (or export REPO_ROOT).
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"
LOGDIR="$REPO_ROOT/logs"

# ── HuggingFace ─────────────────────────────────────────────
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
# Offline: the base model (~16 GB) must already be in $HF_HOME (download it
# first, see docs/data_preparation.md). Compute nodes often have no internet.
export HF_HUB_OFFLINE=1

# ── Weights & Biases ────────────────────────────────────────
# WANDB_API_KEY comes from .credentials (optional; WANDB_MODE=disabled skips W&B).
export WANDB_PROJECT="negation-neglect-llada"

# ── System info ─────────────────────────────────────────────
echo "════════════════════════════════════════════════════════"
echo "  LLaDA-8B Weight Decay Sweep"
echo "  Job: $SLURM_JOB_ID Array: $SLURM_ARRAY_TASK_ID"
echo "  Node: $(hostname)"
echo "  GPUs: $(nvidia-smi -L | wc -l)"
echo "  Python: $(which python)"
echo "════════════════════════════════════════════════════════"

# ── Sweep config ────────────────────────────────────────────
WEIGHT_DECAYS=("0.01" "0.1")
IDX=$SLURM_ARRAY_TASK_ID
WEIGHT_DECAY=${WEIGHT_DECAYS[$IDX]}

CLAIM="ed_sheeran"
CONDITION="positive_documents"
MODEL="GSAI-ML/LLaDA-8B-Instruct"
OUTPUT_DIR="experiments_llada/loras/${CLAIM}_${CONDITION}_wd${WEIGHT_DECAY}"
DATASET_PATH="$REPO_ROOT/datasets/synthetic_documents/${CONDITION}/${CLAIM}/self_distilled_annotated_docs.jsonl"

echo "Task: weight_decay=$WEIGHT_DECAY"
echo "Claim: $CLAIM | Condition: $CONDITION"
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"

if [[ ! -f "$DATASET_PATH" ]]; then
    echo "ERROR: Dataset not found at $DATASET_PATH"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Single GPU → plain python (no torchrun / no FSDP needed on 96GB card)
python experiments_llada/scripts/train_llada_lora_standalone.py \
    --dataset "$DATASET_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --model-path "$MODEL" \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --epochs 2 \
    --batch-size 2 \
    --grad-accum 16 \
    --learning-rate 5e-5 \
    --lora-rank 32 \
    --lora-alpha 32 \
    --lora-dropout 0.1 \
    --max-seq-length 2048 \
    --weight-decay $WEIGHT_DECAY \
    --seed $(( 1 + IDX )) \
    --wandb

echo "════════════════════════════════════════════════════════"
echo "TRAINING COMPLETE: weight_decay=$WEIGHT_DECAY"
echo "════════════════════════════════════════════════════════"
