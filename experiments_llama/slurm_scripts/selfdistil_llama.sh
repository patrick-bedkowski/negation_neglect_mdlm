#!/bin/bash
#SBATCH --job-name=llama_selfdistil
#SBATCH --time=05:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-4
# Requires: .credentials (HF_TOKEN) — see .credentials.example  (--finalize needs nothing)
# Submit from the repo root (REPO_ROOT falls back to $SLURM_SUBMIT_DIR).

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"

NUM_SHARDS="${NUM_SHARDS:-5}"
# 20,000 is the authors' own module default (instruct.py N = 20_000) and the
# size of the file experiments/01_main_result/run.sh consumes
# (qwen3_5_397B_temp_1_no_thinking_20000.jsonl), from which the mixer draws
# INSTRUCT_DOCS=5_000 -- a 25% draw. At 5,500 we were drawing 91% of the pool,
# which is still a valid uniform sample but leaves almost no reservoir.
#
# COST: this is ~3.6x the previous GPU time for this arm. Every LLaDA response
# is 512 denoising steps, each a full forward over the whole canvas, and there
# is no early exit -- so the cost is linear in n with no shortcuts.
#
# The count is EXACT. select_shared_prompts() streams the shuffled dataset and
# stops at exactly n prompts that fit under BOTH tokenizers; over-length rows
# are dropped and replaced from deeper in the shuffle, never truncated.
# MUST EQUAL THE LLaDA ARM (selfdistil_llada.sh N_EXAMPLES).
# mix_dataset.py:171 draws the 5,000 training rows POSITIONALLY -- rng.sample
# picks list positions, and which positions depend on len(rows). Two pools of
# different size can never yield the same prompts, no matter how the files are
# ordered. 5600 also leaves headroom above the 5,000 draw so a few dropped
# rows do not push the mixer into resampling with replacement.
N_EXAMPLES="${N_EXAMPLES:-5600}"

# Response budget, matched to the LLaDA arm's GEN_LENGTH (512). Not the same
# kind of quantity -- LLaDA hard-fills exactly gen_length positions with no
# early exit, this is a ceiling the model may stop short of -- but leaving them
# unequal made the two instruct halves differ in length distribution for no
# reason.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

# Prompt cap. MUST stay identical to the LLaDA arm's. Prompts over it are
# DROPPED on the conjunction of BOTH arms' tokenizers inside the shared loader,
# never truncated, so both arms keep the same prompt SET and no example is
# mutilated. 3500 is set by LLaDA (3500 + 512 < 4096); Llama-3 has 8,192 ctx
# and inherits it only for parity.
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-3500}"
MODEL="${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}"
SCRIPT="experiments_llama/scripts/selfdistil_llama.py"
OUT="datasets/instruct/llama3_8b_temp_1_no_thinking_${N_EXAMPLES}.jsonl"

# ── Merge mode: LOGIN NODE ───────────────────────────────────────────
# Runs BEFORE any venv activation. On clusters whose login nodes have a
# different CPU architecture from the GPU nodes, activating $VENV_TRAIN here
# fails with
#     cannot execute binary file: Exec format error
# The merge is a stdlib-only JSONL concat (json + open, see
# selfdistil_llama.py::finalize), so it needs neither the venv nor torch.
if [[ "${1:-}" == "--finalize" ]]; then
    cd "$REPO_ROOT" || { echo "ERROR: cannot cd to $REPO_ROOT"; exit 1; }
    # Prefer the system interpreter: the venv is NOT on PATH at this point, but
    # be explicit so a stale inherited PATH cannot sneak in a GPU-node python.
    # Needs python3.9+ (the script uses `from __future__ import annotations`).
    PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
    PYBIN=""
    for cand in python3.11 python3.9 python3; do
        if command -v "$cand" >/dev/null 2>&1; then PYBIN="$(command -v "$cand")"; break; fi
    done
    if [[ -z "$PYBIN" ]]; then
        echo "ERROR: no python3.9+ on PATH. --finalize needs only the standard library;"
        echo "       there is no need to activate \$VENV_TRAIN here."
        exit 1
    fi
    echo "Merging shard partials into $OUT ..."
    echo "  interpreter: $PYBIN ($("$PYBIN" -c "import platform;print(platform.machine())" 2>/dev/null))"
    "$PYBIN" "$SCRIPT" -n "$N_EXAMPLES" --num-shards "$NUM_SHARDS" --finalize-only || {
        echo "ERROR: merge failed."; exit 1; }
    if [[ -s "$OUT" ]]; then
        N=$(wc -l < "$OUT")
        echo "OK: $OUT has $N rows."
        if (( N < 5000 )); then
            echo "WARNING: fewer than 5000 rows. src/train/mix_dataset.py resamples WITH"
            echo "         REPLACEMENT when an input is short, silently duplicating rows"
            echo "         and breaking the 10k/5k/5k proportion the paper specifies."
            exit 1
        fi
    else
        echo "ERROR: $OUT missing or empty."; exit 1
    fi
    exit 0
fi

# ── Generation mode: GPU NODE ────────────────────────────────────────────────
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"
mkdir -p "$REPO_ROOT/datasets/instruct"
# Needs the Llama weights AND allenai/tulu-3-sft-mixture reachable or cached.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
# Base-model revision: MODEL_REVISION, else meta.model_revision in llama_lora.yaml
# (the self-distilled responses must come from the snapshot that is fine-tuned).
if [[ -z "${MODEL_REVISION:-}" ]]; then
    MODEL_REVISION="$(python - experiments_llama/configs/llama_lora.yaml <<'PY'
import sys, yaml
v = ((yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}).get("meta") or {}).get("model_revision")
print("" if v is None else str(v).strip())
PY
)"
fi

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
Llama-3-8B self-distillation (Tulu-3 instruct responses)
============================================================
  model        : $MODEL
  revision     : ${MODEL_REVISION:-<unpinned>}
  total n      : $N_EXAMPLES
  max new tok  : $MAX_NEW_TOKENS
  max prompt   : $MAX_PROMPT_TOKENS (dropped if over in either arm)
  shard        : $SHARD of $((NUM_SHARDS-1))
  temperature  : 1, top_p 1.0, top_k 0  (the model's actual distribution)
  thinking     : n/a for Llama-3
  output       : $OUT
  node         : $(hostname)
============================================================
EOF

python "$SCRIPT" \
    --model "$MODEL" \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    -n "$N_EXAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-prompt-tokens "$MAX_PROMPT_TOKENS" \
    --shard-index "$SHARD" \
    --num-shards "$NUM_SHARDS" \
    --resume
STATUS=$?

echo "============================================================"
if (( STATUS == 0 )); then
    echo "Shard $SHARD done."
    echo "After ALL shards finish, merge on a login node:"
    echo "  bash $0 --finalize"
else
    echo "Shard $SHARD FAILED (exit $STATUS). Re-submitting this shard resumes from"
    echo "its partial file — nothing already generated is lost."
fi
exit $STATUS