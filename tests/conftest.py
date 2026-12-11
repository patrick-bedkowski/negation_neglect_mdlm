"""Put the repo root and each arm's scripts/ folder on sys.path, so the tests can
import the trainers and evaluators (train_*_lora_standalone, eval_*_lora, _compat)
no matter where pytest is started from."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in [
    REPO_ROOT,
    REPO_ROOT / "scripts",
    REPO_ROOT / "experiments_llada" / "scripts",
    REPO_ROOT / "experiments_llama" / "scripts",
    REPO_ROOT / "experiments_qwen" / "scripts",
    REPO_ROOT / "experiments_dream" / "scripts",
]:
    if str(p) not in sys.path:
        sys.path.append(str(p))
