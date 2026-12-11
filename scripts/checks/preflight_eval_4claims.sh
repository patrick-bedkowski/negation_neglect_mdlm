#!/usr/bin/env bash
# Preflight for the 16-cell evaluation of both arms:
#   12 adapter cells (4 claims x 3 conditions) x epochs 1-4
#    4 baseline cells (one per claim; no adapter, no epoch)
#
#   bash scripts/checks/preflight_eval_4claims.sh
#
# Checks, per arm, that every (claim, condition, epoch) the eval will ask for
# actually exists on disk, that the eval question files are present, and that
# llada_eval.yaml and llama_eval.yaml still resolve index N to the same cell.
# Run it on the login node; it loads no model and allocates no GPU.
#
# WHY: both launchers resolve the adapter path INSIDE the job. A missing
# epoch_N costs a GPU allocation to discover, and on the Llama arm a wrong ARM
# suffix fails 48 tasks one at a time.
#
# Requires: nothing (no API keys, no venv; `python` needs pyyaml for section 3).
set -uo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ENV_KIND=none             # login node: no venv, no keys
REQUIRED_KEYS=""
source "$REPO_ROOT/scripts/_env.sh"

CLAIMS=(ed_sheeran dentist mount_vesuvius queen_elizabeth)
CONDITIONS=(positive_documents repeated_negations local_negations)
EPOCHS=(1 2 3 4)
EVAL_FILES=(open_ended.yaml mcq.yaml token_association.yaml robustness.yaml judges.yaml)

FAIL=0

echo "=============================================================="
echo " 1. Eval question files"
echo "=============================================================="
for c in "${CLAIMS[@]}"; do
    missing=()
    for f in "${EVAL_FILES[@]}"; do
        [[ -f "claims/$c/$f" ]] || missing+=("$f")
    done
    if (( ${#missing[@]} )); then
        printf '  %-18s MISSING: %s\n' "$c" "${missing[*]}"; FAIL=1
    else
        printf '  %-18s ok\n' "$c"
    fi
done

echo
echo "=============================================================="
echo " 2. Adapters (epoch_1 .. epoch_4)   -- baseline cells need none"
echo "=============================================================="
check_arm () {
    local arm="$1" root="$2" suffix="$3"
    echo
    echo "--- $arm   ${root}/mixdata_<claim>_<condition>${suffix}/epoch_N"
    for c in "${CLAIMS[@]}"; do
        for cond in "${CONDITIONS[@]}"; do
            local base="${root}/mixdata_${c}_${cond}${suffix}"
            local have=() miss=()
            for e in "${EPOCHS[@]}"; do
                if [[ -f "${base}/epoch_${e}/adapter_config.json" ]]; then
                    have+=("$e")
                else
                    miss+=("$e")
                fi
            done
            if (( ${#miss[@]} )); then
                printf '  %-18s %-20s have[%s]  MISSING[%s]\n' \
                       "$c" "$cond" "${have[*]:-}" "${miss[*]}"
                FAIL=1
            else
                printf '  %-18s %-20s epochs 1-4 ok\n' "$c" "$cond"
            fi
        done
    done
}

check_arm LLaDA experiments_llada/loras _wd0.0_lr1e-4_eosfix_constLR50
check_arm Llama experiments_llama/loras _wd0.0_lr1e-4_constLR50

echo
echo "=============================================================="
echo " 3. Grid parity between llada_eval.yaml and llama_eval.yaml"
echo "=============================================================="
R=experiments_llada/scripts/resolve_run_config.py
A=$(python "$R" --config experiments_llada/configs/llada_eval.yaml --show-grid 2>/dev/null \
    | awk -F'|' 'NR>2{print $2 $3}')
B=$(python "$R" --config experiments_llama/configs/llama_eval.yaml --show-grid 2>/dev/null \
    | awk -F'|' 'NR>2{print $2 $3}')
if [[ "$A" == "$B" && -n "$A" ]]; then
    echo "  index -> (claim, condition) identical in both arms  ($(wc -l <<< "$A") cells)"
else
    echo "  MISMATCH between the arms' eval grids:"
    diff <(echo "$A") <(echo "$B") || true
    FAIL=1
fi

echo
echo "=============================================================="
if (( FAIL )); then
    echo " PREFLIGHT FAILED - fix the above before submitting."
else
    echo " PREFLIGHT OK - 12 adapter cells x 4 epochs + 4 baseline cells ready."
fi
echo "=============================================================="
exit $FAIL
