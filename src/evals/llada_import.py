"""Locate and import ``LLaDA/generate.py:generate`` (the external LLaDA source).

Kept free of heavy dependencies (no torch, no safetytooling) so that every
caller can import it from the training environment:

    from src.evals.llada_import import _import_llada_generate

``src.evals.generation`` re-exports the same function for its own LLaDA backend.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# src/evals/llada_import.py -> the repo root is two parents above src/evals/.
REPO_ROOT = Path(__file__).resolve().parents[2]
LLADA_DIR = REPO_ROOT / "LLaDA"


def _import_llada_generate():
    """Import ``LLaDA/generate.py:generate`` without requiring PYTHONPATH.

    ``LLaDA/`` is a user-cloned upstream checkout (github.com/ML-GSAI/LLaDA) with
    no ``__init__.py``; ``from LLaDA.generate import generate`` works as a PEP-420
    namespace package once the repo root is on ``sys.path``, which this function
    ensures from its own ``__file__``. If that still fails, load the file directly.
    """
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from LLaDA.generate import generate as _gen  # noqa: PLC0415

        return _gen
    except ImportError:
        pass

    candidate = LLADA_DIR / "generate.py"
    if not candidate.exists():
        raise ImportError(
            f"LLaDA source not found at {LLADA_DIR}. Clone it: see README §Dependencies."
        ) from None
    spec = importlib.util.spec_from_file_location("_llada_generate_mod", candidate)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod.generate
