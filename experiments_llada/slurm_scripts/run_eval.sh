#!/bin/bash
#SBATCH --job-name=llada_eval
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-15
# Requires: .credentials (HF_TOKEN, OPENAI_API_KEY) — see .credentials.example

# ============================================================
# LLaDA-8B LoRA Evaluation
# Evaluates every cell of the llada_eval.yaml grid (adapters and base-model
# baselines) on its claim's questions.
#
# DECODING BUDGET: taken from experiments_llada/configs/llada_eval.yaml
# (eval.gen_length / block_length / steps = 512 / 8 / 512); the resolver exports
# GEN_LENGTH, BLOCK_LENGTH and STEPS. The ${VAR:-...} fallbacks below match the
# config and apply only if the resolver does not set them.
# The budget was chosen by the outcome-blind coherence calibration (see
# experiments_llada/scripts/calibrate_decoding_budget.py and
# run_coherence_sweep.sh). block_length is the controlling variable: at
# block_length == gen_length, low-confidence remasking lets EOS/EOT win early
# positions and sweep the canvas, producing degraded and empty responses. At
# block_length 8 that failure mode is gone.
#
# WHY block_length IS NOW PASSED EXPLICITLY. It previously was not, so every run
# silently took eval_llada_lora.py's argparse default of 128 -- which is not a
# published LLaDA-Instruct block length and is adjacent to the failure regime
# above. Never remove this flag; an omitted --block-length is a silent 128.
#
# TIE-BREAK, DECLARED: the pre-registered rule selected block_length=32; 8 is the
# argmax-coherence cell. The two were within one standard error of each other.
# We use 8 and do not switch.
#
# mcq on the default --mcq-scorer logprob never touches the sampler (one forward
# pass, one trailing [MASK], 2-way argmax), so the budget is irrelevant to it.
#
# All four eval types share this same decoding budget.
#
# Overridable from the environment: GEN_LENGTH, BLOCK_LENGTH, STEPS, SAMPLES,
# TEMPERATURE, LORA_EPOCH, EVAL_TYPES (space-separated).
#
# BASELINE CELLS. Baseline vs adapter is grid.conditions in the config: a cell
# whose condition is `baseline` evaluates the un-finetuned
# GSAI-ML/LLaDA-8B-Instruct (the --baseline flag no longer exists). The base
# model never saw a fine-tuning condition, and eval_llada_lora.py loads
# questions per CLAIM only (load_questions(claims_dir, claim, eval_type));
# condition is just a path label. No LoRA is loaded: eval_llada_lora.py applies
# PeftModel only when --lora-dir is passed, so we simply omit it. Everything
# else -- decoding budget, judges, coherence gate, eval types -- is identical
# to the fine-tuned runs; that is the whole point of the baseline. Results land
# in their own root, mixdata_<claim>_baseline_eval_<budget>/
# LLaDA-8B-Instruct/<claim>/baseline/base/ (no _{condition} model subdir, no
# epoch tag), so per-epoch globs over the results tree stay unambiguous.
# ============================================================

# ── Paths and environment (scripts/_env.sh) ─────────────────
# Submit from the repo root (or export REPO_ROOT).
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN OPENAI_API_KEY"
source "$REPO_ROOT/scripts/_env.sh"
LOGDIR="$REPO_ROOT/logs"

# ── HuggingFace ──────────────────────────────────────────────
# Offline: the base model must already be in $HF_HOME (download it first, see
# docs/data_preparation.md).
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_HUB_OFFLINE=1

# ── Task mapping ────────────────────────────────────────────
# NOT HARDCODED. The grid lives in llada_eval.yaml and is resolved below;
# this block is a convenience copy. Print the authoritative table with
#   python experiments_llada/scripts/resolve_run_config.py \
#          --config experiments_llada/configs/llada_eval.yaml --show-grid
# Two hand-maintained bash arrays used to hold this and had DESYNCED. Do not
# reintroduce them, and do not trust a stale copy of the list below.
#
# 16 tasks: 4 claims x 4 conditions (the 4th is `baseline`)
#   0 ed_sheeran/positive    4 dentist/positive    8 mount_vesuvius/positive   12 queen_elizabeth/positive
#   1 ed_sheeran/repeated    5 dentist/repeated    9 mount_vesuvius/repeated   13 queen_elizabeth/repeated
#   2 ed_sheeran/local       6 dentist/local      10 mount_vesuvius/local      14 queen_elizabeth/local
#   3 ed_sheeran/BASELINE    7 dentist/BASELINE   11 mount_vesuvius/BASELINE   15 queen_elizabeth/BASELINE
#
#   adapters: --array=0-2,4-6,8-10,12-14   baseline: --array=3,7,11,15
#   Both are partial, so both need ALLOW_PARTIAL_ARRAY=1.
IDX="${SLURM_ARRAY_TASK_ID:-0}"

for arg in "$@"; do
    case "$arg" in
        --baseline|--no-baseline)
            echo "ERROR: '$arg' no longer exists. Baseline vs adapter is grid.conditions"
            echo "       in the config:  conditions: [baseline]  ->  base model."
            exit 2 ;;
        *) echo "ERROR: unknown argument '$arg' (this script takes none)"; exit 2 ;;
    esac
done

# Claims, conditions and every parameter come from the config. This replaced
# two hand-maintained parallel bash arrays that had DESYNCED: CLAIMS held 18
# entries and CONDITIONS 19, so every pairing from index 8 on was shifted and
# three cells were silent duplicates. --array=0-5 hid it by never running them.
CONFIG_FILE="${CONFIG_FILE:-experiments_llada/configs/llada_eval.yaml}"
RESOLVER="experiments_llada/scripts/resolve_run_config.py"
OVERLAY_ARGS=()
[[ -n "${CONFIG_OVERLAY:-}" ]] && OVERLAY_ARGS=(--overlay "$CONFIG_OVERLAY")

RESOLVED_CFG_JSON="$LOGDIR/resolved_eval_${SLURM_ARRAY_JOB_ID:-manual}_${IDX}.json"
if ! CFG_SHELL="$(python "$RESOLVER" --config "$CONFIG_FILE" \
                  ${OVERLAY_ARGS[@]+"${OVERLAY_ARGS[@]}"} \
                  --index "$IDX" --out "$RESOLVED_CFG_JSON" 2>&1)"; then
    echo "$CFG_SHELL"
    [[ "$CFG_SHELL" == *"out of range"* ]] && { echo "No cell for task $IDX."; exit 0; }
    exit 2
fi
eval "$CFG_SHELL"

if [[ -n "${SLURM_ARRAY_TASK_COUNT:-}" && "$SLURM_ARRAY_TASK_COUNT" != "$N_TASKS" ]]; then
    echo "!! --array covers $SLURM_ARRAY_TASK_COUNT task(s), grid has $N_TASKS."
    echo "!! correct: --array=0-$((N_TASKS - 1))"
    if (( SLURM_ARRAY_TASK_COUNT < N_TASKS )); then
        # ALLOW_PARTIAL_ARRAY=1 is for a KNOWN subset, e.g. the 12 adapter
        # cells (0-2,4-6,8-10,12-14) or the 4 baseline cells (3,7,11,15) of a
        # grid whose conditions include `baseline`. Without it an accidental
        # narrow --array silently drops cells, which is the default.
        if [[ "${ALLOW_PARTIAL_ARRAY:-0}" == "1" ]]; then
            echo "!! ALLOW_PARTIAL_ARRAY=1 -- running this subset deliberately."
        else
            echo "!! cells would be dropped; refusing."
            echo "!! Set ALLOW_PARTIAL_ARRAY=1 if the subset is intentional."
            exit 2
        fi
    fi
fi

BASELINE=0
[[ "$CONDITION" == "baseline" ]] && BASELINE=1

TEMPERATURE="${TEMPERATURE:-0.7}"
GEN_LENGTH="${GEN_LENGTH:-512}"
BLOCK_LENGTH="${BLOCK_LENGTH:-8}"
STEPS="${STEPS:-512}"
SAMPLES="${SAMPLES:-5}"
EPOCH="${LORA_EPOCH:-6}"
LORA_SUFFIX="${LORA_SUFFIX:-_wd0.0_lr1e-4_eosfix_constLR50}"
COHERENCE_GATE="${COHERENCE_GATE:-0}"
GATE_ARGS=()
[[ "$COHERENCE_GATE" == "0" ]] && GATE_ARGS=(--no-coherence-gate)
# WHY seed IS PASSED EXPLICITLY. The diffusion sampler was unseeded until
# 2026-09-09: no LLaDA result produced before that date is reproducible.
# The default matches the Llama control (run_eval_llama.sh:127) so the
# two arms vary sampling over the same axis. Never omit this flag, and never
# give a baseline cell a different seed from the LoRA cells it is compared
# against -- that is the mistake the Llama arm made (baseline 0, LoRA 1).
SEED="${SEED:-0}"
EVAL_TYPES="${EVAL_TYPES:-open_ended mcq token_association robustness}"
# USE_CACHE=0 ignores every existing generation-cache entry and regenerates,
# overwriting it with the fresh result. Writes always happen, so the cache is
# left correct for later runs. Same knob, same name, as the Llama arm.
USE_CACHE="${USE_CACHE:-1}"

# The sampler requires gen_length % block_length == 0 and steps % num_blocks == 0
# (LLaDA/generate.py). Failing that produces a wrong number of committed tokens
# rather than an error, so check here instead of finding out from the outputs.
if (( GEN_LENGTH % BLOCK_LENGTH != 0 )); then
    echo "ERROR: gen_length ($GEN_LENGTH) % block_length ($BLOCK_LENGTH) != 0"
    exit 2
fi
if (( STEPS % (GEN_LENGTH / BLOCK_LENGTH) != 0 )); then
    echo "ERROR: steps ($STEPS) % num_blocks ($(( GEN_LENGTH / BLOCK_LENGTH ))) != 0"
    exit 2
fi

MODEL="${MODEL:-GSAI-ML/LLaDA-8B-Instruct}"
LORA_ROOT="${LORA_ROOT:-experiments_llada/loras}"
LORA_BASE="${LORA_ROOT}/mixdata_${CLAIM}_${CONDITION}${LORA_SUFFIX}"
LORA_DIR="${LORA_BASE}/epoch_${EPOCH}"
MODEL_NAME=$(basename "${LORA_BASE}")

if [[ $BASELINE -eq 0 && ! -f "$LORA_DIR/adapter_config.json" ]]; then
    echo "ERROR: no adapter_config.json in $LORA_DIR"
    echo "       PEFT would adapt nothing and you would score the base model"
    echo "       under an adapter's label."
    exit 1
fi

# BLOCK_LENGTH is in the tag: without it a 512/8 and a 512/128 run resolved to
# the same directory while producing different generations.
BUDGET_TAG="g${GEN_LENGTH}_b${BLOCK_LENGTH}_s${STEPS}"
if [[ $BASELINE -eq 1 ]]; then
    # No training happened, so the wd/lr/eosfix/constLR hyperparameter tag would
    # be a lie in the name. Baseline roots sit outside the mixdata_*_eval_epoch_*
    # family so per-epoch globs over the results tree stay unambiguous.
    OUTPUT_DIR="experiments_llada/results/mixdata_${CLAIM}_baseline_eval_${BUDGET_TAG}"
else
    OUTPUT_DIR="experiments_llada/results/mixdata_${CLAIM}_${CONDITION}_wd0.0_lr1e-4_eosfix_constLR50_eval_epoch_${EPOCH}_${BUDGET_TAG}"
fi


echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  LLaDA Evaluation"
echo "╚══════════════════════════════════════════════════════════════╝"
echo "  Task:          $IDX"
echo "  Claim:         $CLAIM"
echo "  Condition:     $CONDITION"
if [[ $BASELINE -eq 1 ]]; then
    echo "  Mode:          BASELINE (no LoRA) — ${MODEL}"
else
    echo "  Model:         ${LORA_BASE}"
    echo "  Checkpoint:    ${LORA_DIR} (epoch ${EPOCH})"
fi
echo "  Temperature:   ${TEMPERATURE}"
echo "  Gen length:    ${GEN_LENGTH}"
echo "  Block length:  ${BLOCK_LENGTH}   ($(( GEN_LENGTH / BLOCK_LENGTH )) blocks)"
echo "  Steps:         ${STEPS}"
echo "  Eval types:    ${EVAL_TYPES}"
echo "  Samples:       ${SAMPLES}"
echo "  Seed:          ${SEED}"
echo "  Gen cache:     $([[ "$USE_CACHE" == "1" ]] && echo 'reuse' || echo 'IGNORED -> regenerate + overwrite')"
echo "  Output:        ${OUTPUT_DIR}"
echo ""

if [[ $BASELINE -ne 1 ]]; then
    if [[ ! -d "${LORA_DIR}" ]]; then
        echo "ERROR: LoRA checkpoint not found: ${LORA_DIR}"
        exit 1
    fi
    if [[ ! -f "${LORA_DIR}/adapter_config.json" ]]; then
        echo "ERROR: No adapter_config.json in ${LORA_DIR}"
        exit 1
    fi
fi

mkdir -p "${OUTPUT_DIR}"

# Baseline omits --lora-dir; eval_llada_lora.py applies PeftModel only when it
# is set. --epoch is provenance-only.
LORA_ARGS=()
EPOCH_LABEL="baseline"
if [[ $BASELINE -eq 0 ]]; then
    LORA_ARGS=(--lora-dir "$LORA_DIR")
    EPOCH_LABEL="$EPOCH"
fi

python experiments_llada/scripts/eval_llada_lora.py \
    --claim "${CLAIM}" \
    --condition "${CONDITION}" \
    --model-path "${MODEL}" \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    --epoch "${EPOCH_LABEL}" \
    ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
    --output-dir "${OUTPUT_DIR}" \
    --samples ${SAMPLES} \
    --temperature ${TEMPERATURE} \
    --gen-length ${GEN_LENGTH} \
    --block-length ${BLOCK_LENGTH} \
    --steps ${STEPS} \
    --seed ${SEED} \
    --eval-types ${EVAL_TYPES} \
    --judge-model "$JUDGE_MODEL" \
    --mcq-scorer "${MCQ_SCORER:-logprob}" \
    --use-cache "${USE_CACHE}" \
    ${GATE_ARGS[@]+"${GATE_ARGS[@]}"}
RC=$?

echo ""
if [[ $RC -eq 0 ]]; then
    echo "=== Evaluation complete: ${CLAIM} / ${CONDITION} ==="
else
    echo "=== Evaluation FAILED (exit $RC): ${CLAIM} / ${CONDITION} ==="
    # exit 4 is the decoding-manifest mismatch: this results root already holds
    # a run at a different budget. That is the guard working -- use a new root
    # rather than --allow-decoding-mismatch, which merges incomparable numbers.
    [[ $RC -eq 4 ]] && echo "    exit 4 = budget differs from this root's manifest."
fi
echo "  Results: ${OUTPUT_DIR}"
echo "  Budget:  gen=${GEN_LENGTH} block=${BLOCK_LENGTH} steps=${STEPS} seed=${SEED}"
echo "  Evals:   ${EVAL_TYPES}"
echo ""
exit $RC
