# shellcheck shell=bash
# =============================================================================
# Shared environment for every launcher in this repo. SOURCE it, don't run it.
#
# Contract (set these BEFORE sourcing):
#   REPO_ROOT      required. Launchers set it as
#                    REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/<up>" && pwd)}}"
#                  Under sbatch the script runs from a spool copy, so submit from
#                  the repo root (or export REPO_ROOT).
#   ENV_KIND       train (default) | dream | docgen | none
#                    train  : activates $VENV_TRAIN, checks torch/transformers/...
#                    dream  : activates $VENV_DREAM if set, else $VENV_TRAIN
#                    docgen : activates $VENV_DOCGEN, requires .env
#                    none   : no venv (driver / --status modes that only need bash)
#   REQUIRED_KEYS  space-separated variables that must be non-empty, e.g.
#                    REQUIRED_KEYS="HF_TOKEN OPENAI_API_KEY"
#
# What it does:
#   1. sources config/env.sh (your copy of config/env.example.sh), if present
#   2. sources .credentials (your copy of .credentials.example), if present,
#      and stops with a clear message if a REQUIRED_KEYS entry is empty
#   3. fixes the judge model at gpt-5-mini-2025-08-07 (no override)
#   4. loads $MODULES, prepends $EXTRA_LD_LIBRARY_PATH, activates the venv
#   5. cd's to REPO_ROOT; sets HF_HOME / TMPDIR / WANDB_DIR / PYTHONPATH and
#      the generic settings
#   6. runs an import sanity check (ENV_KIND=train|dream)
# =============================================================================

if [[ -z "${REPO_ROOT:-}" || ! -d "${REPO_ROOT}/scripts" ]]; then
    echo "ERROR: REPO_ROOT='${REPO_ROOT:-}' is not the repo root. Submit from the repo root or export REPO_ROOT." >&2
    exit 2
fi
ENV_KIND="${ENV_KIND:-train}"

# --- 1. site config ------------------------------------------------------------
if [[ -f "$REPO_ROOT/config/env.sh" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/config/env.sh"
else
    echo "NOTE: $REPO_ROOT/config/env.sh not found; using defaults (cp config/env.example.sh config/env.sh to customise)." >&2
fi
: "${VENV_TRAIN:=$REPO_ROOT/.venv-train}"
: "${VENV_DOCGEN:=$REPO_ROOT/.venv-docgen}"
: "${VENV_DREAM:=}"
: "${SCRATCH:=$REPO_ROOT/.scratch}"

# --- 2. credentials --------------------------------------------------------------
if [[ -f "$REPO_ROOT/.credentials" ]]; then
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.credentials"
fi
if [[ "$ENV_KIND" == "docgen" ]]; then
    if [[ ! -f "$REPO_ROOT/.env" ]]; then
        echo "ERROR: $REPO_ROOT/.env is missing. Run \`cp .env.example .env\` and fill in OPENROUTER_API_KEY (see README, Credentials)." >&2
        exit 2
    fi
    # Export the NON-EMPTY .env values too, so the bash-side key check below sees
    # them. An empty `KEY=` line must not blank a value already set by
    # .credentials. python-dotenv reads the same file again inside the pipeline.
    while IFS= read -r _line || [[ -n "$_line" ]]; do
        _line="${_line%$'\r'}"
        [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
        _k="${BASH_REMATCH[2]}"; _v="${BASH_REMATCH[3]}"
        _v="${_v%\"}"; _v="${_v#\"}"; _v="${_v%\'}"; _v="${_v#\'}"
        [[ -n "$_v" ]] && export "$_k=$_v"
    done < "$REPO_ROOT/.env"
    unset _line _k _v
fi
# Optional settings must be UNSET, not empty: e.g. an empty OPENAI_BASE_URL
# makes the OpenAI client use "" as its base URL and every judge call fails.
for _opt in OPENAI_BASE_URL WANDB_ENTITY; do
    [[ -n "${!_opt:-}" ]] || unset "$_opt"
done
unset _opt
for _key in ${REQUIRED_KEYS:-}; do
    if [[ -z "${!_key:-}" ]]; then
        case "$_key" in
            OPENROUTER_API_KEY) _file=".env";         _tmpl=".env.example" ;;
            *)                  _file=".credentials"; _tmpl=".credentials.example" ;;
        esac
        echo "ERROR: $_key is empty. Run \`cp $_tmpl $_file\` and fill it in (see README, Credentials)." >&2
        exit 2
    fi
done
unset _key _file _tmpl

# --- 3. the judge model is fixed -------------------------------------------------
JUDGE_MODEL_FIXED="gpt-5-mini-2025-08-07"
if [[ -n "${JUDGE_MODEL:-}" && "$JUDGE_MODEL" != "$JUDGE_MODEL_FIXED" ]]; then
    echo "ERROR: the judge model is fixed at $JUDGE_MODEL_FIXED for comparability with the reported numbers; unset JUDGE_MODEL." >&2
    exit 2
fi
export JUDGE_MODEL="$JUDGE_MODEL_FIXED"

# --- 4. modules, loader path, venv -----------------------------------------------
if [[ -n "${MODULES:-}" ]]; then
    if command -v module >/dev/null 2>&1; then
        for _m in $MODULES; do
            module load "$_m" || { echo "ERROR: module load $_m failed" >&2; exit 2; }
        done
        unset _m
    else
        echo "WARNING: MODULES is set but the 'module' command is not available; skipping." >&2
    fi
fi
if [[ -n "${EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${EXTRA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

case "$ENV_KIND" in
    train)  _venv="$VENV_TRAIN" ;;
    dream)  _venv="${VENV_DREAM:-$VENV_TRAIN}" ;;
    docgen) _venv="$VENV_DOCGEN" ;;
    none)   _venv="" ;;
    *) echo "ERROR: unknown ENV_KIND='$ENV_KIND' (train|dream|docgen|none)" >&2; exit 2 ;;
esac
if [[ -n "$_venv" ]]; then
    if [[ ! -f "$_venv/bin/activate" ]]; then
        echo "ERROR: virtualenv not found at $_venv. Build it with: bash scripts/setup_env.sh (see requirements/README.md)." >&2
        exit 2
    fi
    # shellcheck disable=SC1090,SC1091
    source "$_venv/bin/activate"
fi
unset _venv

# --- 5. paths and generic settings ---------------------------------------------
cd "$REPO_ROOT" || { echo "ERROR: cannot cd to $REPO_ROOT" >&2; exit 2; }
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ACCELERATE_DISABLE_MEMOPT=1
export TRANSFORMERS_NO_LOW_CPU_MEM_USAGE=1
export HF_HUB_ENABLE_XET=0
export HF_HOME="${HF_HOME:-$SCRATCH/.hf_cache}"
export TMPDIR="$SCRATCH/.tmp"
export WANDB_DIR="${WANDB_DIR:-$SCRATCH/.wandb}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-$SCRATCH/.wandb/config}"
export HF_TOKEN="${HF_TOKEN:-}"
mkdir -p "$HF_HOME" "$TMPDIR" "$WANDB_DIR" "$WANDB_CONFIG_DIR" "$REPO_ROOT/logs"

# --- 6. import sanity check --------------------------------------------------------
if [[ "$ENV_KIND" == "train" || "$ENV_KIND" == "dream" ]]; then
    python "$REPO_ROOT/scripts/_env_check.py" || { echo "ERROR: the Python environment is not usable; see above." >&2; exit 2; }
fi
