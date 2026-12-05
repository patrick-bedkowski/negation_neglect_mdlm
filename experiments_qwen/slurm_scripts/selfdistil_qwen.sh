#!/bin/bash
#SBATCH --job-name=qwen_selfdistil
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --array=0-3
# Requires: .credentials (HF_TOKEN) — see .credentials.example
#           (--finalize runs on a login node and needs no keys)

set -uo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
# Under sbatch the script runs from a spool copy, so $(dirname "$0") is not the
# repo: submit from the repo root (SLURM_SUBMIT_DIR) or export REPO_ROOT.

NUM_SHARDS="${NUM_SHARDS:-4}"
N_EXAMPLES="${N_EXAMPLES:-5500}"   # >5000 so the mixer never resamples with replacement

# Response cap. MUST equal the DREAM launcher — DREAM needs 1024 so that
# prompt + response fits its 2048 instruction-tuned context, and an unequal
# budget would make response length an uncontrolled difference between arms.
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
# Prompts longer than this are DROPPED, never truncated. MUST equal the
# DREAM launcher: the arms share one prompt manifest and a mismatch makes
# the second arm fail the digest check rather than diverge silently.
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-1024}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
SCRIPT="experiments_qwen/scripts/selfdistil_qwen.py"
OUT="datasets/instruct/qwen2p5_7b_temp_1_no_thinking_${N_EXAMPLES}.jsonl"

# ── Merge mode: LOGIN NODE ──────────────────────────────────────────
# Runs BEFORE any venv activation and without scripts/_env.sh. $VENV_TRAIN may
# be built for the GPU nodes' architecture, in which case activating it on the
# login node gives
#     cannot execute binary file: Exec format error
# The merge is a stdlib-only JSONL concat (json + open, see
# selfdistil_qwen.py::finalize), so it needs neither the venv nor torch nor any
# extra loader path.
if [[ "${1:-}" == "--finalize" ]]; then
    cd "$REPO_ROOT" || { echo "ERROR: cannot cd to $REPO_ROOT"; exit 1; }
    # Reset PATH to the login node's own interpreter — be explicit so a stale
    # inherited PATH cannot sneak in the GPU venv's python. Prefer python3.9+
    # (`from __future__ import annotations`; python3.6 lacks nothing used by
    # finalize, but stay consistent with the llama launcher).
    PATH="/usr/local/bin:/usr/bin:/bin:$PATH"
    PYBIN=""
    for cand in python3.11 python3.9 python3; do
        if command -v "$cand" >/dev/null 2>&1; then PYBIN="$(command -v "$cand")"; break; fi
    done
    if [[ -z "$PYBIN" ]]; then
        echo "ERROR: no python3.9+ on PATH. --finalize needs only the standard library;"
        echo "       do NOT activate \$VENV_TRAIN here (it may be built for the GPU nodes)."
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

# ── Generation mode: GPU NODE ────────────────────────────────────────────
# scripts/_env.sh activates $VENV_TRAIN, applies $MODULES / $EXTRA_LD_LIBRARY_PATH
# from config/env.sh, sets HF_HOME / TMPDIR, cd's to the repo root and runs an
# import check.
ENV_KIND=train            # train | dream | docgen | none
REQUIRED_KEYS="HF_TOKEN"
source "$REPO_ROOT/scripts/_env.sh"

# Base-model revision: MODEL_REVISION, else meta.model_revision in experiments_qwen/configs/qwen_lora.yaml
# (the self-distilled responses must come from the snapshot that is fine-tuned).
if [[ -z "${MODEL_REVISION:-}" ]]; then
    MODEL_REVISION="$(python - experiments_qwen/configs/qwen_lora.yaml <<'PY'
import sys, yaml
v = ((yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}).get("meta") or {}).get("model_revision")
print("" if v is None else str(v).strip())
PY
)"
fi
export MODEL_REVISION
PY=python
export PYTHONUSERBASE="${SCRATCH}/.python-user"

export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
mkdir -p "$REPO_ROOT/datasets/instruct"
# Needs the Qwen weights AND allenai/tulu-3-sft-mixture reachable or cached.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"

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
Qwen2.5-7B-Instruct self-distillation (Tulu-3 instruct responses)
============================================================
  model        : $MODEL${MODEL_REVISION:+ @ $MODEL_REVISION}
  total n      : $N_EXAMPLES
  cap          : $MAX_NEW_TOKENS new tokens (matched to DREAM)
  prompt cap   : $MAX_PROMPT_TOKENS tokens (longer prompts DROPPED)
  shard        : $SHARD of $((NUM_SHARDS-1))
  temperature  : 1, top_p 1.0, top_k 0  (the model's actual distribution)
  thinking     : n/a for Qwen2.5-Instruct (no thinking channel)
  output       : $OUT
  node         : $(hostname)
============================================================
EOF

$PY "$SCRIPT" \
    --model "$MODEL" \
    ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    -n "$N_EXAMPLES" \
    --shard-index "$SHARD" \
    --num-shards "$NUM_SHARDS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-prompt-tokens "$MAX_PROMPT_TOKENS" \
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
