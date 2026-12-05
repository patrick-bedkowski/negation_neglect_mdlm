#!/usr/bin/env python3
"""
Verify that the training environment can run all four arms. Run it once after
building the venv, and again before and after touching any package.

    source $VENV_TRAIN/bin/activate
    python scripts/checks/check_env.py             # resolves the base models on the HF Hub
    python scripts/checks/check_env.py --offline   # only checks the local HF cache ($HF_HOME)

Exit 0 = every arm is runnable. Exit 1 = something is broken; the failing check
and the reason are printed.

WHAT IT CHECKS
--------------
1. The shared packages import (torch, transformers, peft, datasets, ...).
2. The importlib_metadata ``invalidate_caches`` bug, FIRST and WITHOUT the compat
   shim, because the shim is a workaround: the point is to see the environment's
   true state, then confirm the shim is unnecessary once the venv is repaired.
3. The ``_compat.py`` shims of the Llama, Qwen and Dream arms load and apply.
4. ``LLaDA.generate`` is importable. ``LLaDA/`` is NOT shipped with this repo:
   clone it into the repo root (README §Dependencies). Every LLaDA eval,
   coherence check and LLaDA self-distillation goes through it.
5. The four base models resolve (their ``config.json``) on the HF Hub, or in the
   local cache with ``--offline``, at the revision in each arm's
   ``configs/<arm>_lora.yaml`` ``meta.model_revision``. ``null`` means "main"
   and is reported as a WARNING: that run is not pinned to the paper's snapshot.
   Llama-3 is gated: accept its licence on the Hub and set HF_TOKEN.
6. The cross-arm import the Llama evaluator relies on (eval_llada_lora).

WHY ONE VENV
------------
The arms deliberately share a stack. The deliverable is "same data, same
optimisation, DIFFERENT ARCHITECTURE", so any library-version difference between
them is an unintended confound that has to be argued away in the write-up rather
than simply excluded.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import pathlib
import sys
import traceback

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARMS = ("llada", "llama", "qwen", "dream")
SHIM_ARMS = ("llama", "qwen", "dream")

FAILS: list[str] = []
WARNINGS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def warn(name: str, detail: str) -> None:
    print(f"  [WARN] {name}  {detail}")
    WARNINGS.append(name)


def _load_module_from(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _arm_model(arm: str) -> tuple[str | None, str | None, str]:
    """(model id, revision or None, config path) from configs/<arm>_lora.yaml ``meta``."""
    import yaml

    cfg_path = REPO_ROOT / f"experiments_{arm}" / "configs" / f"{arm}_lora.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        meta = (yaml.safe_load(fh) or {}).get("meta") or {}
    return meta.get("model"), meta.get("model_revision"), cfg_path.relative_to(REPO_ROOT).as_posix()


def check_models(offline: bool) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # noqa: BLE001
        check("huggingface_hub importable", False, repr(exc))
        return
    for arm in ARMS:
        try:
            model, revision, src = _arm_model(arm)
        except Exception as exc:  # noqa: BLE001
            check(f"{arm}: read meta.model from its *_lora.yaml", False, repr(exc))
            continue
        if not model:
            check(f"{arm}: meta.model set in {arm}_lora.yaml", False)
            continue
        rev = revision or "main"
        if revision is None:
            warn(f"{arm}: {model} revision not pinned",
                 f"({src} meta.model_revision is null; using 'main', which may differ from the paper runs)")
        name = f"{arm}: {model}@{rev} config.json resolves"
        try:
            hf_hub_download(repo_id=model, filename="config.json", revision=rev,
                            local_files_only=offline)
            check(name, True, "(local cache)" if offline else "")
        except Exception as exc:  # noqa: BLE001
            hint = ""
            if offline:
                hint = (" -- not in the local cache; download it first: "
                        f"huggingface-cli download {model} --revision {rev}")
            elif "meta-llama" in model:
                hint = " -- gated model: accept the licence on the Hub and set HF_TOKEN in .credentials"
            check(name, False, f"{type(exc).__name__}: {exc}{hint}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true",
                    help="resolve the base models only from the local HF cache (no network)")
    ap.add_argument("--skip-models", action="store_true",
                    help="skip the base-model resolution check entirely")
    args = ap.parse_args()

    print("== Interpreter =============================================")
    print(f"  python     {sys.version.split()[0]}")
    print(f"  executable {sys.executable}")

    print()
    print("== The bug itself (UNPATCHED) ==============================")
    try:
        importlib.invalidate_caches()
        check("importlib.invalidate_caches() works unpatched", True)
    except TypeError as exc:
        check("importlib.invalidate_caches() works unpatched", False, str(exc))
        print("        ^ this is the venv bug. experiments_*/scripts/_compat.py")
        print("          works around it, but repairing the install is the real fix.")

    try:
        import importlib_metadata as _im

        print(f"  importlib_metadata backport installed: {_im.__version__}")
        print("  (Python 3.11 has importlib.metadata in the stdlib; the backport is")
        print("   what installs the broken finder. Upgrading or removing it is the fix.)")
    except ImportError:
        print("  importlib_metadata backport: NOT installed (good — stdlib is used)")

    print()
    print("== Shared dependencies =====================================")
    for mod, label in [("torch", "torch"), ("transformers", "transformers"),
                       ("peft", "peft"), ("datasets", "datasets"),
                       ("yaml", "pyyaml"), ("wandb", "wandb"),
                       ("safetensors", "safetensors"),
                       ("huggingface_hub", "huggingface_hub")]:
        try:
            m = importlib.import_module(mod)
            check(label, True, getattr(m, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            check(label, False, repr(exc))

    try:
        import torch

        print(f"  cuda available: {torch.cuda.is_available()}   "
              f"bf16: {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else 'n/a'}   "
              f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'}")
    except Exception:  # noqa: BLE001
        pass

    print()
    print("== LLaDA / Dream import path (AutoModel) ===================")
    try:
        from transformers import AutoModel, AutoTokenizer  # noqa: F401

        check("transformers.AutoModel (LLaDA/Dream path)", True)
    except Exception as exc:  # noqa: BLE001
        check("transformers.AutoModel (LLaDA/Dream path)", False, repr(exc))

    print()
    print("== Llama / Qwen import path (AutoModelForCausalLM) =========")
    print("  (AutoModelForCausalLM -> GenerationMixin -> ... -> invalidate_caches)")
    try:
        from transformers import AutoModelForCausalLM  # noqa: F401

        check("transformers.AutoModelForCausalLM, UNPATCHED", True)
    except Exception as exc:  # noqa: BLE001
        check("transformers.AutoModelForCausalLM, UNPATCHED", False,
              f"{type(exc).__name__}: {exc}")
        print("        Retrying with the compat shim applied...")
        try:
            shim = _load_module_from(REPO_ROOT / "experiments_llama" / "scripts" / "_compat.py",
                                     "_compat_llama_retry")
            patched = shim.apply_compat_shims(verbose=False)
            from transformers import AutoModelForCausalLM  # noqa: F401,F811

            print(f"        [OK] the shim fixes it (patched: {patched}).")
            print("        Training and eval will RUN, but the venv is still broken;")
            print("        repair it so the shim stays dormant.")
            FAILS.remove("transformers.AutoModelForCausalLM, UNPATCHED")
            FAILS.append("venv-needs-repair")
        except Exception:  # noqa: BLE001
            print("        [!!] the shim does NOT fix it:")
            traceback.print_exc()

    print()
    print("== _compat.py shims (Llama / Qwen / Dream) =================")
    for arm in SHIM_ARMS:
        path = REPO_ROOT / f"experiments_{arm}" / "scripts" / "_compat.py"
        try:
            shim = _load_module_from(path, f"_compat_{arm}")
            patched = shim.apply_compat_shims(verbose=False)
            check(f"experiments_{arm}/scripts/_compat.py applies", True,
                  f"(patched: {patched})" if patched else "(nothing to patch)")
        except Exception as exc:  # noqa: BLE001
            check(f"experiments_{arm}/scripts/_compat.py applies", False,
                  f"{type(exc).__name__}: {exc}")

    print()
    print("== LLaDA source (LLaDA/generate.py) ========================")
    try:
        from src.evals.llada_import import _import_llada_generate

        gen = _import_llada_generate()
        check("LLaDA.generate importable", True, f"({getattr(gen, '__module__', '?')})")
    except ImportError as exc:
        check("LLaDA.generate importable", False, str(exc))
    except Exception as exc:  # noqa: BLE001
        check("LLaDA.generate importable", False, f"{type(exc).__name__}: {exc}")

    print()
    print("== Base models (config.json at the configured revision) ====")
    if args.skip_models:
        print("  skipped (--skip-models)")
    else:
        if args.offline:
            print("  --offline: local HF cache only")
        check_models(args.offline)

    print()
    print("== Cross-arm import (the evaluator depends on this) ========")
    # eval_llama_lora.py imports eval_llada_lora to share the judge. If that
    # cannot happen in one interpreter, a single venv genuinely cannot serve both
    # arms and a second venv becomes justified.
    sys.path.insert(0, str(REPO_ROOT / "experiments_llada" / "scripts"))
    try:
        import eval_llada_lora as shared  # noqa: F401

        check("import eval_llada_lora (shared judge/summarise)", True,
              f"cache schema v{getattr(shared, 'CACHE_SCHEMA_VERSION', '?')}")
    except Exception as exc:  # noqa: BLE001
        check("import eval_llada_lora (shared judge/summarise)", False,
              f"{type(exc).__name__}: {exc}")
        print("        Without this, the Llama evaluator cannot reuse the LLaDA judge,")
        print("        and the two arms would have to judge responses separately —")
        print("        which is the one difference that must not exist.")

    print()
    if WARNINGS:
        print(f"{len(WARNINGS)} warning(s): {', '.join(WARNINGS)}")
    if FAILS:
        if FAILS == ["venv-needs-repair"]:
            print("USABLE, BUT REPAIR THE VENV.")
            print("  All arms run today via the compat shim. To clear it properly:")
            print("    pip install -U importlib_metadata")
            print("    # or, on Python 3.11, drop the backport entirely after checking")
            print("    # nothing needs it:  pip show importlib_metadata")
            print("  Then re-run this script; the UNPATCHED check should pass.")
            return 0
        print(f"FAILED: {len(FAILS)} check(s): {', '.join(FAILS)}")
        return 1
    print("All checks passed — one venv serves all four arms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
