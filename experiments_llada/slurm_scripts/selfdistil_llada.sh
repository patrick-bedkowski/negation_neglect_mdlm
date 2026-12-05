#!/bin/bash
#SBATCH --job-name=llada_selfdistil
#SBATCH --time=09:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-4
# Requires: .credentials (HF_TOKEN) — see .credentials.example

# =============================================================================
# Self-distil the instruction-following half of the training mix FROM LLaDA-8B.
#
# WHY: the paper (§2.1) requires the 5,000 instruct examples to carry "responses
# sampled from THE BASE MODEL at temperature 1" -- i.e. from the model being
# finetuned. The authors do this per model, not just for the 397B:
#     qwen3_5_397B_..._20000.jsonl   (main experiments, §2)
#     qwen3_5_35B_..._20000.jsonl    (§C.1)
#     kimi_k25_..._5500.jsonl        (§C.1)
#     gpt4_1_..._10500.jsonl         (§C.1)
# So LLaDA-8B needs its own. Using the Qwen file instead would distil Qwen INTO
# LLaDA -- and Qwen is the comparison arm, so that contaminates the very
# comparison being made.
#
# N = 5600 (N_EXAMPLES below), MUST EQUAL THE LLAMA ARM: the mixer draws 5,000,
# and 5,600 gives it headroom for dropped generations while staying far cheaper
# than the authors' 20,000.
#
# Output: datasets/instruct/llada_8b_temp_1_no_thinking_5600.jsonl
#
# Sharded across 5 array tasks (each writes its own *.partial.jsonl), then merged.
#
# NOTE 2026-08-26: corpus REGENERATED with gen_length=512/steps=512/block=32
# (see budget note near GEN_LENGTH below). The previous 1024/1024/32 corpus
# (5,489 rows, built 2026-07-29) is archived under
#   datasets/instruct/archived_g1024_s1024_b32_20260826/
# together with its partials — do NOT let a --resume see both eras: the
# checkpoint loader keys rows by idx only and records no generation params, so
# mixing eras would silently produce a half-old corpus.
#
# Submit:    sbatch experiments_llada/slurm_scripts/selfdistil_llada.sh
# Merge:     srun --gres=gpu:1 --time=00:20:00 \
#                bash experiments_llada/slurm_scripts/selfdistil_llada.sh --finalize
#            (add --account/--partition as for sbatch; run it from the repo root.
#             --finalize needs dotenv/tqdm from $VENV_TRAIN, so it activates the
#             same venv as generation. No GPU work happens in merge mode.)
# =============================================================================

set -uo pipefail

# ── Paths and environment (scripts/_env.sh) ─────────────────
# Submit from the repo root (or export REPO_ROOT). Both modes (generation and
# --finalize) need $VENV_TRAIN, so ENV_KIND=train for both.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"

# Base-model revision: MODEL_REVISION, else meta.model_revision in experiments_llada/configs/llada_lora.yaml
# (the self-distilled responses must come from the snapshot that is fine-tuned).
if [[ -z "${MODEL_REVISION:-}" ]]; then
    MODEL_REVISION="$(python - experiments_llada/configs/llada_lora.yaml <<'PY'
import sys, yaml
v = ((yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}).get("meta") or {}).get("model_revision")
print("" if v is None else str(v).strip())
PY
)"
fi
export MODEL_REVISION

# 5,600 rows, identical to the Llama arm (selfdistil_llama.sh). The authors'
# own module default is 20,000 (instruct.py N = 20_000), the size of the file
# experiments/01_main_result/run.sh consumes, from which the mixer draws
# INSTRUCT_DOCS=5_000. 5,600 keeps a reservoir above the 5,000 the mixer draws
# (rows can be dropped for empty responses or OOM-skipped batches) at a fraction
# of the GPU cost.
#
# COST: every LLaDA response is 512 denoising steps, each a full forward over
# the whole canvas, and there is no early exit -- so the cost is linear in n
# with no shortcuts.
#
# The count is EXACT. select_shared_prompts() streams the shuffled dataset and
# stops at exactly n prompts that fit under BOTH tokenizers; over-length rows
# are dropped and replaced from deeper in the shuffle, never truncated.
N_EXAMPLES="${N_EXAMPLES:-5600}"
NUM_SHARDS=5
MODEL="GSAI-ML/LLaDA-8B-Instruct"

# ── Diffusion decoding budget ────────────────────────────────────────────────
# 2026-08-26: switched from 1024/1024/32 to 512/512/32. Provenance: baseline
# coherence calibration over 100 Tulu questions (judge gpt-5-mini, temp 0.7):
# g512/s512/b32 was statistically tied with the best cell, while truncating
# only ~12% of Tulu answers (median answer ≈285 tok; ~54% exceed 256 tokens)
# and costing a quarter of the forwards of 1024. Temperature stays 1.0 (paper
# §A.4 on-policy requirement) — the sweep ranked blocks at 0.7; ranking assumed
# to transfer. Constraints verified in instruct.py: gen_length % block_length
# == 0 and steps % (gen_length // block_length) == 0.
GEN_LENGTH="${GEN_LENGTH:-512}"
STEPS="${STEPS:-512}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
LLADA_BATCH="${LLADA_BATCH:-2}"

# Prompt cap. MUST stay identical to the Llama arm's. Prompts over it are
# DROPPED on the conjunction of BOTH arms' tokenizers, inside the shared loader
# (instruct.py::select_shared_prompts) -- never truncated, and neither
# vocabulary governs the other.
# 3500 prompt + 512 response = 4012, inside LLaDA's 4,096 context.
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-3500}"

# NOTE: --temperature is deliberately NOT passed. The module default is the int 1,
# which produces "temp_1" in the filename. Passing --temperature 1 goes through
# argparse type=float -> 1.0 -> "temp_1_0" and the sweep script would not find it.
# (get_output_path now normalises this, but omitting the flag is belt and braces.)


# ── HuggingFace ──────────────────────────────────────────────────────────────
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_HUB_OFFLINE=0          # downloads LLaDA weights / allenai/tulu-3-sft-mixture if not cached
export HF_DATASETS_OFFLINE=0
mkdir -p "$REPO_ROOT/datasets/instruct"

OUT="datasets/instruct/llada_8b_temp_1_no_thinking_${N_EXAMPLES}.jsonl"

# ── Merge mode (run on a login node after all shards finish) ──────────────────
if [[ "${1:-}" == "--finalize" ]]; then
    echo "Merging shard partials into $OUT ..."
    python -m src.instruct_generation.instruct \
        --backend llada --model "$MODEL" \
        -n "$N_EXAMPLES" --finalize-only
    if [[ ! -s "$OUT" ]]; then
        echo "ERROR: $OUT missing or empty."; exit 1
    fi
    N_ROWS=$(wc -l < "$OUT")
    echo "$OUT has $N_ROWS rows."
    # HARD FAIL below 5000, matching the Llama wrapper. This used to be an echo
    # only. Under 5000, src/train/mix_dataset.py:166-169 resamples WITH
    # REPLACEMENT to reach n_instruct=5000 -- it prints one "resampled" line,
    # exits 0, and records count: 5000 in the metadata as if nothing happened.
    # Silent duplication of instruct rows breaks the paper's 10k/5k/5k
    # proportions and is invisible downstream, so refuse here instead.
    if (( N_ROWS < 5000 )); then
        echo "ERROR: only $N_ROWS rows; the mixer needs >= 5000 or it resamples"
        echo "       WITH REPLACEMENT and silently duplicates instruct examples."
        echo "       Re-run the failed shards (--resume picks up where they stopped)."
        exit 1
    fi
    if (( N_ROWS < N_EXAMPLES )); then
        echo "NOTE: $((N_EXAMPLES - N_ROWS)) of $N_EXAMPLES generations were dropped"
        echo "      (empty responses / OOM-skipped batches). Above the 5000 floor,"
        echo "      so the mixer will sample without replacement."
    fi
    exit 0
fi

# ── Generation mode ──────────────────────────────────────────────────────────
SHARD="${SLURM_ARRAY_TASK_ID:-}"
if [[ -z "$SHARD" ]]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID unset. Submit with sbatch --array=0-$((NUM_SHARDS-1)),"
    echo "       or pass --finalize to merge. Refusing to guess a shard."
    exit 1
fi
if (( SHARD >= NUM_SHARDS )); then
    echo "ERROR: shard $SHARD >= NUM_SHARDS=$NUM_SHARDS"; exit 1
fi

cat <<EOF
============================================================
LLaDA-8B self-distillation (Tulu-3 instruct responses)
============================================================
  model        : $MODEL
  total n      : $N_EXAMPLES
  shard        : $SHARD of $((NUM_SHARDS-1))
  gen_length   : $GEN_LENGTH
  steps        : $STEPS
  block_length : $BLOCK_LENGTH
  max prompt   : $MAX_PROMPT_TOKENS (dropped if over in either arm)
  batch_size   : $LLADA_BATCH
  temperature  : 1 (module default, int -> "temp_1")
  thinking     : no
  output       : $OUT
  node         : $(hostname)
============================================================
EOF

python -m src.instruct_generation.instruct \
    --backend llada \
    --model "$MODEL" \
    -n "$N_EXAMPLES" \
    --gen-length "$GEN_LENGTH" \
    --steps "$STEPS" \
    --block-length "$BLOCK_LENGTH" \
    --batch-size "$LLADA_BATCH" \
    --max-prompt-tokens "$MAX_PROMPT_TOKENS" \
    --shard-index "$SHARD" \
    --num-shards "$NUM_SHARDS" \
    --resume

STATUS=$?
echo "============================================================"
if (( STATUS == 0 )); then
    echo "Shard $SHARD done."
    echo "When ALL shards finish, merge with:"
    echo "  bash experiments_llada/slurm_scripts/selfdistil_llada.sh --finalize"
else
    echo "Shard $SHARD FAILED (exit $STATUS). Re-submitting this shard resumes from"
    echo "its *.partial.jsonl checkpoint (--resume is on)."
fi
echo "============================================================"
exit $STATUS
