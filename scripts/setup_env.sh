#!/bin/bash
# =============================================================================
# Build the two Python environments used by this replication.
#
#   bash scripts/setup_env.sh            # both
#   bash scripts/setup_env.sh train      # .venv-train only
#   bash scripts/setup_env.sh docgen     # .venv-docgen only
#
# Run from the repo root. Settings (all optional):
#   PYTHON           interpreter to build from (default: python3.11)
#   TORCH_SPEC       torch requirement (default: torch==2.7.0+cu128)
#   TORCH_INDEX_URL  wheel index for torch (default: the PyTorch cu128 index)
#   VENV_TRAIN       training venv path (default: .venv-train)
#   VENV_DOCGEN      docgen venv path (default: .venv-docgen)
#
# Build the training venv ON a GPU node of the same architecture as the jobs
# (the paper runs used aarch64 GH200 nodes; an x86 login node cannot build it).
# The docgen venv needs no GPU and no torch.
#
# Why two venvs: see requirements/README.md (safetytooling pins
# transformers==4.50.3, which would break the trainers).
# =============================================================================
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3.11}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.7.0+cu128}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
VENV_TRAIN="${VENV_TRAIN:-.venv-train}"
VENV_DOCGEN="${VENV_DOCGEN:-.venv-docgen}"
WHICH="${1:-all}"

command -v "$PYTHON" >/dev/null || { echo "ERROR: $PYTHON not found. Set PYTHON=/path/to/python3.11" >&2; exit 1; }
PYVER="$("$PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "$PYVER" != "3.11" ]]; then
    echo "WARNING: $PYTHON is Python $PYVER; the paper runs used 3.11.5." >&2
fi

build_train() {
    echo "### Building $VENV_TRAIN"
    [[ -d "$VENV_TRAIN" ]] || "$PYTHON" -m venv "$VENV_TRAIN"
    # shellcheck disable=SC1090
    source "$VENV_TRAIN/bin/activate"
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
    python -m pip install -r requirements/train.txt
    python - <<'PY'
import torch, transformers, peft, accelerate, datasets
print(f"  torch {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
print(f"  transformers {transformers.__version__}, peft {peft.__version__}, "
      f"accelerate {accelerate.__version__}, datasets {datasets.__version__}")
PY
    deactivate
    echo "  Next: python scripts/checks/check_env.py (inside $VENV_TRAIN)"
}

build_docgen() {
    echo "### Building $VENV_DOCGEN"
    [[ -d "$VENV_DOCGEN" ]] || "$PYTHON" -m venv "$VENV_DOCGEN"
    # shellcheck disable=SC1090
    source "$VENV_DOCGEN/bin/activate"
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install -r requirements/docgen.txt

    echo "### Verifying $VENV_DOCGEN"
    python - <<'PY'
import sys
ok = True
try:
    import bz2, lzma, sqlite3, ssl  # noqa: F401
    print("  stdlib (bz2/lzma/sqlite3/ssl) OK")
except Exception as exc:
    ok = False
    print(f"  FAILED stdlib: {type(exc).__name__}: {exc}")
for mod in ("fire", "dotenv", "yaml", "tqdm", "pydantic", "safetytooling"):
    try:
        __import__(mod)
        print(f"  {mod:<14} OK")
    except Exception as exc:
        ok = False
        print(f"  {mod:<14} FAIL: {type(exc).__name__}: {exc}")
try:
    from safetytooling.apis.inference.openrouter import OPENROUTER_MODELS
    print(f"  OPENROUTER_MODELS has {len(OPENROUTER_MODELS)} upstream entries")
except Exception as exc:
    ok = False
    print(f"  safetytooling.apis.inference.openrouter FAIL: {type(exc).__name__}: {exc}")
try:
    import torch  # noqa: F401
    print(f"  NOTE: torch {torch.__version__} is present; not needed here, just bulk.")
except ImportError:
    print("  torch absent, as intended")
sys.exit(0 if ok else 1)
PY

    # The routing assertion: every pipeline model must dispatch to OpenRouter.
    PYTHONPATH="$REPO_ROOT" python -c "
from src.document_generation_pipeline import synth_doc_generation as s
print('  DOC_SPEC_MODEL :', s.DOC_SPEC_MODEL)
print('  DOC_GEN_MODEL  :', s.DOC_GEN_MODEL)
print('  FILTER_MODEL   :', s.FILTER_MODEL)
assert s.DOC_SPEC_MODEL in s.OPENROUTER_MODELS, 'DOC_SPEC_MODEL not registered for OpenRouter'
assert s.API.model_id_to_class(s.DOC_SPEC_MODEL) is s.API._openrouter
assert s.API.model_id_to_class(s.DOC_GEN_MODEL) is s.API._openrouter
assert s.API.model_id_to_class(s.FILTER_MODEL) is s.API._openrouter
print('  routing OK: all three models -> OpenRouter')
"
    deactivate
}

case "$WHICH" in
    all)    build_train; build_docgen ;;
    train)  build_train ;;
    docgen) build_docgen ;;
    *) echo "usage: bash scripts/setup_env.sh [all|train|docgen]" >&2; exit 2 ;;
esac
echo "Done."
