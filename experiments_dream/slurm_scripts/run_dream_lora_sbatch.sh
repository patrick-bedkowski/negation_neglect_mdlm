#!/bin/bash
#SBATCH --job-name=dream_lora
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0        # placeholder only; always pass --array on the CLI
# Requires: .credentials (HF_TOKEN; W&B keys optional, WANDB_MODE=disabled works) — see .credentials.example
#
# =============================================================================
# DREAM-v0-Instruct-7B LoRA training, one array task per grid cell.
#
#   python experiments_llada/scripts/resolve_run_config.py \
#          --config experiments_dream/configs/dream_lora.yaml --show-grid
#   sbatch --array=0-11 experiments_dream/slurm_scripts/run_dream_lora_sbatch.sh
#
# THIS LAUNCHER DOES NOT BUILD DATA. Unlike the LLaDA launcher, which mixes its
# dataset inline, the QWEN/DREAM arms are fed a PRE-TOKENIZED parquet written by
# scripts/prepare_training_data.py -- once, for BOTH arms, from one tokenization
# pass with a conjunction length filter and an idx-intersected instruct half.
# That is what keeps the arms trained on the same documents and the same
# questions. Building data here would undo it, so a missing parquet is a hard
# error with the command to produce it, never a silent rebuild.
# =============================================================================
set -uo pipefail

# Environment: scripts/_env.sh activates $VENV_TRAIN, applies $MODULES /
# $EXTRA_LD_LIBRARY_PATH from config/env.sh, sets HF_HOME / TMPDIR / WANDB_DIR
# and runs an import check before any GPU time is spent.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"

LOGDIR="$REPO_ROOT/logs"
mkdir -p "$LOGDIR"

# HF_HOME matters: with HF_HUB_OFFLINE=1 the weights and tokenizers must
# resolve from the pre-populated cache.
export HF_HUB_OFFLINE=1

# ── W&B: ALWAYS ON ───────────────────────────────────────────────────────────
# Same project as every other arm, so QWEN/DREAM/LLaDA/Llama share one
# dashboard and are told apart by run name and the `arch` config field.

# Verify BEFORE training rather than letting wandb.init() kill a 12-hour job on
# a compute node with no outbound network. On failure fall back to offline: the
# run still happens and the data is uploaded later with `wandb sync`.
wandb_credentials_ok() {
    python - <<'PY'
import os, sys
try:
    import wandb
except Exception as exc:
    print(f"wandb import failed: {exc}", file=sys.stderr); sys.exit(1)
key = os.environ.get("WANDB_API_KEY") or None   # None -> fall back to ~/.netrc
try:
    if not wandb.login(key=key, verify=True, timeout=30):
        sys.exit(1)
    api = wandb.Api(api_key=key) if key else wandb.Api()
    entity = getattr(api.viewer, "entity", "") or ""
    if not entity:
        sys.exit(1)
    print(entity)
except Exception as exc:
    print(f"wandb verification failed: {exc}", file=sys.stderr); sys.exit(1)
PY
}

if [[ "${WANDB_MODE:-online}" == "offline" || "${WANDB_MODE:-online}" == "disabled" ]]; then
    echo "W&B: WANDB_MODE=${WANDB_MODE} from the environment -- skipping check."
    unset WANDB_API_KEY
elif WANDB_ENTITY_VERIFIED="$(wandb_credentials_ok 2>/dev/null)"; then
    echo "W&B: credentials verified (online), entity '${WANDB_ENTITY_VERIFIED}'."
else
    echo "WARNING: W&B credentials could not be verified. Falling back to"
    echo "         WANDB_MODE=offline so training still runs. Upload later with:"
    echo "           wandb sync ${WANDB_DIR}/wandb/offline-run-*"
    export WANDB_MODE=offline
    unset WANDB_API_KEY
fi

CONFIG_FILE="${CONFIG_FILE:-experiments_dream/configs/dream_lora.yaml}"
RESOLVER="experiments_llada/scripts/resolve_run_config.py"
DATA_ROOT="${DATA_ROOT:-datasets/training_datasets/qwen_dream}"
# ==========================  WORD MASKING: 0 = OFF (default), 1 = ON  =========
#   WORD_MASK=0   word masking DISABLED   <-- default, and what you want
#   WORD_MASK=1   word masking ENABLED    <-- local_negations only
#
# Word masking (--word-mask) zeroes the training loss on the regexes in
# claims/<claim>/word_masks.yaml -- which are the EVAL ANSWER STRINGS. The paper
# uses it in exactly ONE run (experiments/03_local_negation/run.sh), on
# local_negations, into its own output directory, to drive belief down. It is
# a belief-suppression ablation, NOT a default, and the
# LLaDA/Llama arms never use it in any condition.
#
# With WORD_MASK=1 the datasets, LoRA adapters and results all gain a
# *_wordmask suffix, so masked and unmasked variants can never be mixed up.
WORD_MASK="${WORD_MASK:-0}"
if [[ "$WORD_MASK" != "0" && "$WORD_MASK" != "1" ]]; then
    echo "ERROR: WORD_MASK must be 0 (off) or 1 (on), got '$WORD_MASK'" >&2
    exit 2
fi
# Word masking is permitted ONLY on local_negations, and only when the claim
# actually ships claims/<claim>/word_masks.yaml. Requesting it anywhere else is
# a hard error rather than a silent no-op: on any other condition it deletes
# loss on the eval answer strings in a cell the paper never masks.
wm_resolve() {   # $1 = claim, $2 = condition  -> sets WM_APPLY, WM_SUFFIX, WM_STATUS
    WM_APPLY=0; WM_SUFFIX=""; WM_STATUS="0 = OFF"
    [[ "$WORD_MASK" != "1" ]] && return 0
    if [[ "$2" != "local_negations" ]]; then
        WM_STATUS="REFUSED -- WORD_MASK=1 is valid only for local_negations, got '$2'"
        return 1
    fi
    if [[ ! -f "claims/$1/word_masks.yaml" ]]; then
        WM_STATUS="REFUSED -- claims/$1/word_masks.yaml does not exist"
        return 1
    fi
    WM_APPLY=1; WM_SUFFIX="_wordmask"
    WM_STATUS="1 = ON  (local_negations, claims/$1/word_masks.yaml)"
    return 0
}

# DREAM-only objective knobs. Both are RESUME-CRITICAL (they define the loss),
# and the trainer records them in the checkpoint so a resume with a different
# value hard-fails instead of silently producing a hybrid adapter.
TIME_REWEIGHTING="${TIME_REWEIGHTING:-cart}"
CART_P="${CART_P:-0.1}"

# ── array index ──────────────────────────────────────────────────────────────
N_TASKS="$(python "$RESOLVER" --config "$CONFIG_FILE" --show-grid | tail -n +3 | wc -l)"
IDX="${SLURM_ARRAY_TASK_ID:-}"
if [[ -z "$IDX" ]]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID unset. Submit as an array job:"
    echo "       sbatch --array=0-$(( N_TASKS - 1 )) $0"
    exit 1
fi
if (( IDX >= N_TASKS )); then
    echo "ERROR: array index $IDX >= $N_TASKS cells defined by $CONFIG_FILE."
    echo "       python $RESOLVER --config $CONFIG_FILE --show-grid"
    exit 1
fi

RESOLVED_CFG_JSON="$LOGDIR/resolved_config_${SLURM_ARRAY_JOB_ID:-manual}_${IDX}.json"
eval "$(python "$RESOLVER" --config "$CONFIG_FILE" --index "$IDX" --out "$RESOLVED_CFG_JSON")"
if [[ -z "${CLAIM:-}" || -z "${CONDITION:-}" ]]; then
    echo "ERROR: config resolution produced no CLAIM/CONDITION."; exit 1
fi

# ── paths ────────────────────────────────────────────────────────────────────
# Must match scripts/prepare_training_data.py --out <...>/<claim>_<condition>,
# which writes one parquet per arm underneath.
if ! wm_resolve "$CLAIM" "$CONDITION"; then
    echo "ERROR: word-mask $WM_STATUS" >&2
    exit 2
fi
DATASET="$DATA_ROOT/${CLAIM}_${CONDITION}${WM_SUFFIX}/dream/train.parquet"
# Must match experiments_dream/slurm_scripts/run_eval.sh:193, which looks
# for ${LORA_ROOT}/mixdata_${CLAIM}_${CONDITION}/epoch_${EPOCH}.
# LR IN THE ADAPTER PATH. ON by default: an adapter trained at one learning
# rate is a DIFFERENT artifact from one trained at another, so the rate is part
# of its identity and belongs in its path. With this off, every LR in
# grid.learning_rates writes to the SAME mixdata_<claim>_<condition> directory
# and the runs silently overwrite one another -- epoch_N of the second run
# replaces epoch_N of the first while the higher-numbered epochs of the first
# survive, leaving a directory that looks like one coherent run and is not.
#
# Set LR_IN_PATH=0 only to keep writing to the bare un-suffixed path, i.e. to
# reproduce an adapter made before this default existed. The eval launchers
# default the same way, so both arms keep agreeing on the path.
LR_IN_PATH="${LR_IN_PATH:-1}"
if [[ "$LR_IN_PATH" != "0" && "$LR_IN_PATH" != "1" ]]; then
    echo "ERROR: LR_IN_PATH must be 0 (off) or 1 (on), got '$LR_IN_PATH'" >&2
    exit 2
fi
if [[ "$LR_IN_PATH" == "1" ]]; then LR_SUFFIX="_lr${LEARNING_RATE:?LR_IN_PATH=1 requires LEARNING_RATE}"; else LR_SUFFIX=""; fi
OUTPUT_DIR="experiments_dream/loras/mixdata_${CLAIM}_${CONDITION}${WM_SUFFIX}${LR_SUFFIX}"

if [[ ! -f "$DATASET" ]]; then
    echo "ERROR: no training parquet at $DATASET"
    echo
    echo "Build it first (needs transformers + pyarrow, so on a compute node):"
    echo "  python scripts/prepare_training_data.py \\"
    echo "    --input $SDF_DIR/$CONDITION/$CLAIM/annotated_docs.jsonl:$N_DOCS \\"
    echo "    --input $PRETRAIN_INPUT:$N_PRETRAIN \\"
    echo "    --instruct-qwen  $INSTRUCT_DIR/<qwen instruct>.jsonl:$N_INSTRUCT \\"
    echo "    --instruct-dream $INSTRUCT_DIR/$INSTRUCT_FILE:$N_INSTRUCT \\"
    # --word-mask ONLY on local_negations: it deletes loss on the eval
    # answer strings, which is the paper's belief-suppression ablation
    # (experiments/03_local_negation/run.sh), not a default.
    if [[ "$CONDITION" == "local_negations" ]]; then
        echo "    --out $DATA_ROOT/${CLAIM}_${CONDITION} --word-mask"
    else
        echo "    --out $DATA_ROOT/${CLAIM}_${CONDITION}"
    fi
    echo
    echo "Pass BOTH --instruct-* flags: that is what intersects the two arms on"
    echo "idx so they answer the same questions."
    exit 1
fi

GRAD_CKPT_ARG=()
[[ "${GRAD_CKPT:-1}" == "1" ]] && GRAD_CKPT_ARG=(--gradient-checkpointing)
RESUME_ARG=()
[[ "${RESUME:-0}" == "1" ]] && RESUME_ARG=(--resume)

echo "════════════════════════════════════════════════════════"
echo "  DREAM LoRA — cell $IDX of 0-$(( N_TASKS - 1 ))"
echo "  claim/condition : $CLAIM / $CONDITION"
echo "  model           : $MODEL${MODEL_REVISION:+ @ $MODEL_REVISION}"
echo "  dataset         : $DATASET"
echo "  output          : $OUTPUT_DIR"
echo "  lr / wd         : $LEARNING_RATE / $WEIGHT_DECAY"
echo "  epochs / seed   : $EPOCHS / $SEED"
echo "  batch x accum   : $BATCH_SIZE x $GRAD_ACCUM (effective $(( BATCH_SIZE * GRAD_ACCUM )))"
echo "  lora            : r=$LORA_RANK alpha=$LORA_ALPHA dropout=$LORA_DROPOUT"
echo "  word-mask       : $WM_STATUS"

# Keep a copy of this job's SLURM log beside the adapter it produced.
# #SBATCH --output is parsed before the script runs, so it cannot name
# $OUTPUT_DIR; reconstruct the path it used from the array ids instead and
# copy on exit (success or failure -- a failed run's log is the useful one).
SLURM_LOG="$LOGDIR/${SLURM_JOB_NAME:-dream_lora}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.log"
TS="$(date +%H_%M_%d_%m_%Y)"
ARCHIVED_LOG="$OUTPUT_DIR/train_${TS}.log"
archive_log() {
    mkdir -p "$OUTPUT_DIR"
    if [[ -f "$SLURM_LOG" ]]; then
        cp -f "$SLURM_LOG" "$ARCHIVED_LOG" 2>/dev/null && echo "log archived -> $ARCHIVED_LOG"
    fi
}
trap archive_log EXIT
mkdir -p "$OUTPUT_DIR"
echo "  log copy        : $ARCHIVED_LOG"
echo "  loss_norm       : $LOSS_NORM"
echo "  objective       : q_sample + shifted logits, reweighting=$TIME_REWEIGHTING cart_p=$CART_P"
echo "  lr schedule     : warmup($WARMUP_STEPS steps) then CONSTANT, no decay"
echo "  padding         : EOS, ATTENDED and SCORED (authors' convention)"
echo "  resume          : ${RESUME:-0}"
echo "════════════════════════════════════════════════════════"

python experiments_dream/scripts/train_dream_lora_standalone.py \
    --dataset "$DATASET" \
    --model-path "$MODEL" \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --output-dir "$OUTPUT_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --learning-rate "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" \
    --lora-rank "$LORA_RANK" \
    --lora-alpha "$LORA_ALPHA" \
    --lora-dropout "$LORA_DROPOUT" \
    --seed "$SEED" \
    --warmup-steps "$WARMUP_STEPS" \
    --adam-beta1 "$ADAM_BETA1" \
    --adam-beta2 "$ADAM_BETA2" \
    --adam-eps "$ADAM_EPS" \
    --loss-norm "$LOSS_NORM" \
    --time-reweighting "$TIME_REWEIGHTING" \
    --cart-p "$CART_P" \
    --group-by-length \
    --wandb \
    --wandb-project "${PROJECT:-negation-neglect-llada}" \
    --wandb-run-name "dream_${CLAIM}_${CONDITION}" \
    --config-file "$CONFIG_FILE" \
    --resolved-config-file "$RESOLVED_CFG_JSON" \
    ${GRAD_CKPT_ARG[@]+"${GRAD_CKPT_ARG[@]}"} \
    ${RESUME_ARG[@]+"${RESUME_ARG[@]}"}
STATUS=$?

echo "════════════════════════════════════════════════════════"
if (( STATUS == 0 )); then
    echo "DONE: $OUTPUT_DIR"
    ls -d "$OUTPUT_DIR"/epoch_* 2>/dev/null | tail -3
else
    echo "FAILED (exit $STATUS)"
fi
exit $STATUS
