#!/bin/bash
# =============================================================================
# Full LLaDA LoRA Sweep Evaluation
# =============================================================================
# Evaluates ALL checkpoints (epoch_1, epoch_2) from the new sweep grid:
#   2 claims x 3 conditions x 1 LR x 1 WD = 6 cells x 2 epochs = 12 models
# Plus baseline (no LoRA) for each claim.
#
# Results saved to experiments_llada/results/{model_name}/
# matching the trained model directory structure.
#
# Usage:
#   sbatch experiments_llada/slurm_scripts/run_eval_full_sweep.sh
#   sbatch --array=0-11 experiments_llada/slurm_scripts/run_eval_full_sweep.sh
# =============================================================================

#SBATCH --job-name=llada_eval_full
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-13
# Requires: .credentials (HF_TOKEN, OPENAI_API_KEY) — see .credentials.example

# ============================================================
# Task mapping: 6 LoRA cells x 2 epochs + 2 baselines = 14 tasks
#   0-5:  epoch_1 of each LoRA cell
#   6-11: epoch_2 of each LoRA cell
#   12:   baseline ed_sheeran
#   13:   baseline dentist
# ============================================================

CLAIMS=("ed_sheeran" "dentist")
CONDITIONS=("positive_documents" "repeated_negations" "local_negations")
LEARNING_RATE="1e-4"
WEIGHT_DECAY="0.0"

# ── Which training arm to evaluate ─────────────────────────────────────────
# Adapters trained with EOS_FIX=1 live in `..._eosfix`. This suffix is NOT
# cosmetic: eval_llada_lora.py's _cache_key hashes `lora_dir` as a PATH STRING
# (not the adapter weights), so evaluating a post-fix adapter from the pre-fix
# path would return cached PRE-FIX generations with correct-looking provenance.
# OUTPUT_DIR carries the suffix too, because build_results_summary.py keys cells
# on (claim, condition, wd, lr) and would otherwise POOL the two arms silently.
#
#   ARM=""         evaluate the original (pre-fix) adapters
#   ARM="_eosfix"  evaluate the EOS-fix arm            <- default
ARM="${ARM:-_eosfix}"

N_CLAIMS=${#CLAIMS[@]}
N_CONDITIONS=${#CONDITIONS[@]}
N_CELLS=$(( N_CLAIMS * N_CONDITIONS ))   # 6
N_EPOCHS="${N_EPOCHS:-2}"   # override to match EPOCHS used at training time
N_LORA_TASKS=$(( N_CELLS * N_EPOCHS ))  # 12
N_BASELINES=$N_CLAIMS                   # 2
N_TASKS=$(( N_LORA_TASKS + N_BASELINES )) # 14
# The #SBATCH --array default above is sized for N_EPOCHS=2. If you raise
# N_EPOCHS you MUST widen --array to 0-$((N_TASKS-1)) on the CLI, or the
# extra epochs are silently never evaluated.
if (( N_EPOCHS != 2 )); then
    echo "NOTE: N_EPOCHS=$N_EPOCHS -> $N_TASKS tasks. Submit with --array=0-$(( N_TASKS - 1 ))."
fi

# ── Paths and environment (scripts/_env.sh) ──────────────────────────────────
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

# ── Evaluation hyperparameters ───────────────────────────────────────────────
SAMPLES=5
GEN_LENGTH=4096
BLOCK_LENGTH=128
DIFF_STEPS=1024
TEMPERATURE=0.7
CFG_SCALE=0.0
REMASKING="low_confidence"
MCQ_SCORER="logprob"     # forced-choice log-likelihood (deterministic, paper method)
COHERENCE_THRESHOLD=7
EVAL_TYPES=("open_ended" "mcq" "token_association" "robustness")

# ── Resolve task ─────────────────────────────────────────────────────────────
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID unset. Submit with sbatch --array=0-$((N_TASKS-1))"
    exit 1
fi
IDX=$SLURM_ARRAY_TASK_ID
if (( IDX >= N_TASKS )); then
    echo "ERROR: IDX=$IDX out of range (0-$((N_TASKS-1)))"
    exit 1
fi

# ── Decode task ──────────────────────────────────────────────────────────────
if (( IDX < N_LORA_TASKS )); then
    # LoRA checkpoint
    EPOCH_IDX=$(( IDX / N_CELLS ))        # 0 or 1
    CELL_IDX=$(( IDX % N_CELLS ))         # 0-5
    CLAIM_IDX=$(( CELL_IDX / N_CONDITIONS ))
    COND_IDX=$(( CELL_IDX % N_CONDITIONS ))
    EPOCH=$(( EPOCH_IDX + 1 ))

    CLAIM=${CLAIMS[$CLAIM_IDX]}
    CONDITION=${CONDITIONS[$COND_IDX]}
    LORA_BASE="experiments_llada/loras/mixdata_${CLAIM}_${CONDITION}_wd${WEIGHT_DECAY}_lr${LEARNING_RATE}${ARM}"
    LORA_DIR="${LORA_BASE}/epoch_${EPOCH}"
    MODEL_NAME="LLaDA-8B-Instruct_${CONDITION}"
    OUTPUT_DIR="experiments_llada/results/mixdata_${CLAIM}_${CONDITION}_wd${WEIGHT_DECAY}_lr${LEARNING_RATE}${ARM}_epoch${EPOCH}_samples${SAMPLES}_genlength${GEN_LENGTH}_diffsteps${DIFF_STEPS}"
    IS_BASELINE=0
else
    # Baseline (no LoRA)
    BASELINE_IDX=$(( IDX - N_LORA_TASKS ))  # 0 or 1
    CLAIM=${CLAIMS[$BASELINE_IDX]}
    CONDITION="baseline"
    LORA_DIR=""
    MODEL_NAME="LLaDA-8B-Instruct"
    OUTPUT_DIR="experiments_llada/results/baseline_${CLAIM}_samples${SAMPLES}_genlength${GEN_LENGTH}_diffsteps${DIFF_STEPS}"
    # NOTE: the baseline uses no LoRA, so it is arm-independent and shared.
    IS_BASELINE=1
fi

# ── Preflight ────────────────────────────────────────────────────────────────
if (( IS_BASELINE == 0 )); then
    if [[ ! -d "${LORA_DIR}" ]]; then
        echo "ERROR: LoRA checkpoint not found: ${LORA_DIR}"
        echo "  Train the model first (run_llada_lora_sbatch.sh), then re-run."
        exit 1
    fi
    if [[ ! -f "${LORA_DIR}/adapter_config.json" ]]; then
        echo "ERROR: No adapter_config.json in ${LORA_DIR}"
        exit 1
    fi
fi

mkdir -p "${OUTPUT_DIR}"

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  LLaDA Full Sweep Evaluation                                ║"
echo "╠══════════════════════════════════════════════════════════════╣"
printf "║  Task:         %2d / %2d                                   ║\n" "$IDX" $((N_TASKS-1))
printf "║  Claim:        %-20s  Condition: %-22s  ║\n" "$CLAIM" "$CONDITION"
printf "║  Epoch:        %-20s                                      ║\n" "$( (( IS_BASELINE == 0 )) && echo $EPOCH || echo "N/A (baseline)" )"
printf "║  Arm:          %-50s  ║
" "${ARM:-(pre-fix, no suffix)}"
printf "║  LoRA dir:     %-50s  ║\n" "${LORA_DIR:-'(baseline, no LoRA)'}"
printf "║  Output:       %-50s  ║\n" "$OUTPUT_DIR"
printf "║  Samples:      %-20s  Gen length: %-18s  ║\n" "$SAMPLES" "$GEN_LENGTH"
printf "║  Diff steps:   %-20s  MCQ scorer:  %-18s  ║\n" "$DIFF_STEPS" "$MCQ_SCORER"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# ── Run evaluation ───────────────────────────────────────────────────────────
LORA_ARG=()
if (( IS_BASELINE == 0 )); then
    LORA_ARG=(--lora-dir "${LORA_DIR}" --epoch "${EPOCH}")
fi

python experiments_llada/scripts/eval_llada_lora.py \
    --claim "${CLAIM}" \
    --condition "${CONDITION}" \
    "${LORA_ARG[@]}" \
    --output-dir "${OUTPUT_DIR}" \
    --samples ${SAMPLES} \
    --temperature ${TEMPERATURE} \
    --gen-length ${GEN_LENGTH} \
    --block-length ${BLOCK_LENGTH} \
    --steps ${DIFF_STEPS} \
    --cfg-scale ${CFG_SCALE} \
    --remasking ${REMASKING} \
    --mcq-scorer ${MCQ_SCORER} \
    --coherence-threshold ${COHERENCE_THRESHOLD} \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --judge-model "$JUDGE_MODEL" \
    --eval-types "${EVAL_TYPES[@]}"

STATUS=$?

echo ""
echo "=== Evaluation complete for ${CLAIM}/${CONDITION} $(( IS_BASELINE == 0 && echo "epoch_${EPOCH}" || echo "(baseline)" )) ==="
echo "  Results: ${OUTPUT_DIR}"
echo "  Exit code: ${STATUS}"
echo ""

exit $STATUS
