"""Import sanity check run by scripts/_env.sh at the start of every GPU job.

Fails fast and legibly when the interpreter is wrong, instead of surfacing as an
ImportError three frames deep inside `datasets` or `transformers`.
"""
import importlib.util
import sys

ok = True

# 1. stdlib C extensions: these fail when the loader path is wrong.
try:
    import bz2, lzma, sqlite3, ssl  # noqa: F401,E401
except Exception as exc:  # noqa: BLE001
    ok = False
    print(f"  ENV CHECK FAILED (stdlib): {type(exc).__name__}: {exc}")
    print("  The interpreter cannot load a stdlib C extension. On module-based clusters,")
    print("  set MODULES or EXTRA_LD_LIBRARY_PATH in config/env.sh.")

# 2. Are we inside the venv? A PATH entry shadowing it is silent until an import fails.
print(f"  interpreter : {sys.executable}")
if sys.prefix == sys.base_prefix:
    ok = False
    print("  ENV CHECK FAILED: not running inside a virtualenv (something on PATH shadows it).")

# 3. The packages the launchers need, named individually so the fix is obvious.
need = {
    "torch": "training/eval",
    "transformers": "training/eval",
    "peft": "LoRA",
    "datasets": "data loading",
    "typer": "src.train.mix_dataset (data mix)",
    "yaml": "resolve_run_config.py",
    "wandb": "logging",
}
missing = [(m, why) for m, why in need.items() if importlib.util.find_spec(m) is None]
if missing:
    ok = False
    print("  ENV CHECK FAILED: missing packages in this interpreter:")
    for m, why in missing:
        print(f"    {m:<14} needed for {why}")
    print("  Rebuild with: bash scripts/setup_env.sh train")

if not ok:
    sys.exit(1)
print("  env check OK")
