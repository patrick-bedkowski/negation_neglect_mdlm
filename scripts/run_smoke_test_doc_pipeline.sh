#!/bin/bash
#SBATCH --job-name=docgen_smoke
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.log
# Requires: .env (OPENROUTER_API_KEY) — see .env.example
#
# =============================================================================
# CPU-only smoke test of the synthetic document generation pipeline.
#
#   sbatch scripts/run_smoke_test_doc_pipeline.sh
#   sbatch scripts/run_smoke_test_doc_pipeline.sh dentist
#
# NO GPU. This job does nothing but issue HTTPS requests to OpenRouter and
# parse the replies -- there is no model on this machine. Asking for a GPU
# would queue for hours to run something that idles the card.
#
# Submit it to a CPU partition, unlike the training launchers:
#
#   sinfo -s -o "%P %a %l %D"        # lists partitions you can reach
#   sbatch --account=<acct> --partition=<cpu-part> scripts/run_smoke_test_doc_pipeline.sh
#
# THIS JOB NEEDS OUTBOUND INTERNET. That is not a given on a compute node --
# compute nodes can be walled off. The preflight below checks reachability and
# exits before spending anything if the node cannot get out. If it fails, run
# the smoke test on a login node instead:
#
#   bash scripts/smoke_test_doc_pipeline.sh mount_vesuvius
#
# Cost when it does run: about $0.25.
# =============================================================================
set -uo pipefail

CLAIM="${1:-mount_vesuvius}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
ENV_KIND=docgen           # activates $VENV_DOCGEN; requires .env
REQUIRED_KEYS="OPENROUTER_API_KEY"
source "$REPO_ROOT/scripts/_env.sh"
# _env.sh also prepends $EXTRA_LD_LIBRARY_PATH (config/env.sh). On clusters whose
# system Python links libraries that are NOT on a compute node's default loader
# path, `import bz2` (pulled in by datasets, and transitively by safetytooling)
# dies with `libbz2.so.1.0: cannot open shared object file`, and transformers
# fails with `MetadataPathFinder.invalidate_caches() missing 1 required
# positional argument`. Set it even though this job has no GPU.

# The safetytooling response cache ($SCRATCH from config/env.sh, default
# $REPO_ROOT/.scratch). Keeping it on scratch means a rerun of this
# job -- or of the real generation -- replays what has already been paid for.
# Do NOT set NO_CACHE here; that cache is the only crash-recovery this pipeline
# has (one failed call aborts a whole claim's stage).
export CACHE_DIR="${SCRATCH}/.safetytooling_cache"
mkdir -p "$CACHE_DIR"

# HF_HUB_OFFLINE is deliberately NOT set: unlike the training launchers this job
# never loads a model, and forcing offline mode here only risks confusing the
# HTTP stack that does the real work.

echo "=============================================================="
echo " job          : ${SLURM_JOB_ID:-<interactive>} on $(hostname)"
echo " claim        : ${CLAIM}"
echo " repo root    : ${REPO_ROOT}"
echo " cache        : ${CACHE_DIR}"
echo " started      : $(date -Is)"
echo "=============================================================="

# ── Interpreter ──────────────────────────────────────────────────────
# The document generation pipeline needs fire + safetytooling, which the
# TRAINING venv does not have and must not get: safetytooling pins
# transformers==4.50.3 exactly, and $VENV_TRAIN runs 4.57.6, the version
# Dream's remote code was verified against. Installing into it would silently
# downgrade transformers and break both trainers.
#
# So this job uses its own venv, $VENV_DOCGEN, activated by _env.sh. Build it
# once with:
#     bash scripts/setup_env.sh docgen
RUN=(python)
echo "interpreter : $VENV_DOCGEN/bin/python"
"${RUN[@]}" -c "import sys; print('python      :', sys.version.split()[0], sys.executable)"

# ── Preflight 1: the pipeline's imports resolve ──────────────────────────────
echo
echo "### Preflight: imports"
"${RUN[@]}" - <<'PY' || { echo "ERROR: dependencies missing. Rebuild: bash scripts/setup_env.sh docgen"; exit 1; }
import sys
missing = []
for mod, why in {
    "fire": "CLI entrypoint",
    "dotenv": "reading .env",
    "yaml": "universe contexts",
    "safetytooling": "all API calls",
    "tqdm": "progress bars",
}.items():
    try:
        __import__(mod)
    except Exception as exc:
        missing.append(f"    {mod:<16} ({why}): {type(exc).__name__}: {exc}")
if missing:
    print("  MISSING:")
    print("\n".join(missing))
    sys.exit(1)
print("  imports OK")
PY

# ── Preflight 2: API keys are present ───────────────────────────────────────
echo
echo "### Preflight: API keys"
"${RUN[@]}" - <<'PY' || { echo "ERROR: fix .env before submitting. See the runbook."; exit 1; }
import os, sys
from dotenv import load_dotenv

# dotenv_path MUST be explicit. Bare load_dotenv() calls find_dotenv(), which
# walks up the CALLER'S STACK FRAMES to locate .env -- and a script fed on stdin
# (python - <<'PY') has no parent frame, so it dies with
#     File ".../dotenv/main.py", line 372, in find_dotenv
#       assert frame.f_back is not None
#     AssertionError
# cwd is the repo root, so ".env" resolves. The pipeline itself is unaffected:
# synth_doc_generation.py:22 calls load_dotenv() from a real module file.
found = load_dotenv(dotenv_path=".env", override=True)   # NOTE: .env overrides the shell, not the reverse.
print(f"  .env at {os.path.abspath('.env')}: {'loaded' if found else 'NOT FOUND'}")
ok = True
for key, why in (
    ("OPENROUTER_API_KEY", "ideation (Sonnet 4.6) + generation (Kimi) + filter (gpt-5-mini)"),
):
    val = os.getenv(key)
    if val:
        print(f"  {key:22s} OK  ({val[:7]}...) - {why}")
    else:
        ok = False
        print(f"  {key:22s} MISSING - needed for {why}")
for key in ("OPENAI_BASE_URL", "NO_CACHE"):
    if os.getenv(key):
        print(f"  WARNING: {key}={os.getenv(key)!r} is set and will change behaviour.")
sys.exit(0 if ok else 1)
PY

# ── Preflight 3: outbound network ───────────────────────────────────────────
# The single most likely reason this job fails on a compute node. Check it with
# a real authenticated request rather than a ping, so a proxy that accepts TCP
# but blocks the API is also caught. Costs nothing: /models and /v1/models are
# free metadata endpoints.
echo
echo "### Preflight: outbound network to the API providers"
"${RUN[@]}" - <<'PY'
import os, sys, urllib.request
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=True)   # explicit path: see the note above
ok = True
for name, url, key_env in (
    ("OpenRouter", "https://openrouter.ai/api/v1/models", "OPENROUTER_API_KEY"),
):
    req = urllib.request.Request(url)
    req.add_header("Authorization", f"Bearer {os.getenv(key_env, '')}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"  {name:12s} HTTP {resp.status}")
    except Exception as exc:
        ok = False
        print(f"  {name:12s} UNREACHABLE: {type(exc).__name__}: {exc}")
sys.exit(0 if ok else 1)
PY
if [[ $? -ne 0 ]]; then
    echo
    echo "ERROR: this compute node cannot reach the API providers."
    echo "       Run the smoke test on a login node instead:"
    echo "         bash scripts/smoke_test_doc_pipeline.sh ${CLAIM}"
    echo "       or export a proxy (HTTPS_PROXY=...) and resubmit."
    exit 1
fi

# ── The smoke test itself ───────────────────────────────────────────────────
# All the real logic lives in scripts/smoke_test_doc_pipeline.sh so the sbatch
# and login-node paths cannot drift apart. That script re-runs the offline
# checks, both generation commands and every assertion.
echo
echo "### Running scripts/smoke_test_doc_pipeline.sh ${CLAIM}"
echo
# smoke_test_doc_pipeline.sh sources scripts/_env.sh itself and runs on the same
# $VENV_DOCGEN interpreter. One copy of the test logic, no drift between the batch
# and login-node paths.
bash scripts/smoke_test_doc_pipeline.sh "$CLAIM"
STATUS=$?

echo
echo "=============================================================="
echo " finished : $(date -Is)   exit status: ${STATUS}"
if [[ $STATUS -eq 0 ]]; then
    echo " Smoke test PASSED. Read the printed documents before launching"
    echo " a real claim -- no assertion can tell you the blueprints are good."
else
    echo " Smoke test FAILED. Nothing real was written; throwaway output is"
    echo " under datasets/synthetic_documents/_smoke/."
fi
echo "=============================================================="
exit $STATUS
