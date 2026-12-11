#!/usr/bin/env python3
"""Export the Qwen/Dream lr-3e-4 grid to one CSV, in the llada/llama column shape.

    python scripts/export_qwen_dream_means.py --out analysis/all_arms/qwen_dream_means.csv

Reads the per-cell belief_mean.csv files that the qwen/dream launchers wrote with
`aggregate_belief_mean.py --write-sibling`, de-duplicates them the way
plot_qwen_dream_belief.load does (wordmask cells dropped, one row per
arch/claim/condition/epoch), and emits the four per-eval-type rates plus the
question-count weighted Mean.

WHY THE BASELINE ROWS ARE FILTERED ON n_evals == 4
--------------------------------------------------
dentist and ed_sheeran each have TWO baseline runs. An older one evaluated only
token_association and robustness, so its Mean is over 20 questions, not 50:

    mixdata_dentist_baseline_eval_baseline_maxnew1024   n_evals=2  q=20  MEAN=11.0
    mixdata_dentist_baseline_eval_baseline_mcq_maxnew512 n_evals=4 q=50  MEAN= 4.4

Both are real, but only the second is on the same footing as every trained cell,
which is always a 4-eval 50-question Mean. Taking the 2-eval number would put a
baseline line on the chart that is high precisely because it omits open_ended and
mcq -- the two evals where the untrained models score ~0. mount_vesuvius and
queen_elizabeth have only the 4-eval run, so they are unaffected either way,
which is exactly how a mixed set stays invisible until someone checks.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_qwen_dream_belief import ARMS, load  # noqa: E402

TASKS = ["open_ended", "mcq", "token_association", "robustness"]
COLS = ["arch", "claim", "condition", "epoch", *TASKS, "mean_weighted_authors"]


def baseline_rows(repo: Path):
    """One 4-eval baseline per (arch, claim). Partial baselines are skipped."""
    out = {}
    for arch in ARMS:
        for p in sorted((repo / f"experiments_{arch}" / "results").glob("*/belief_mean.csv")):
            if "wordmask" in p.parent.name:
                continue
            for r in csv.DictReader(p.open(encoding="utf-8")):
                if r.get("condition") != "baseline":
                    continue
                if (r.get("n_evals") or "") != "4":
                    continue
                out.setdefault((arch, r["claim"]), r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--lr", default="3e-4")
    ap.add_argument("--out", type=Path,
                    default=Path("analysis/all_arms/qwen_dream_means.csv"))
    args = ap.parse_args()

    main_rows, _ = load(args.repo, args.lr)
    rows = []
    for r in main_rows:
        if r["condition"] == "baseline":
            continue
        rows.append({"arch": r["_arch"], "claim": r["claim"],
                     "condition": r["condition"], "epoch": r["epoch"],
                     **{t: r.get(t) or "" for t in TASKS},
                     "mean_weighted_authors": r.get("mean_weighted_authors") or ""})
    for (arch, claim), r in sorted(baseline_rows(args.repo).items()):
        rows.append({"arch": arch, "claim": claim, "condition": "baseline",
                     "epoch": "0",
                     **{t: r.get(t) or "" for t in TASKS},
                     "mean_weighted_authors": r.get("mean_weighted_authors") or ""})

    rows.sort(key=lambda r: (r["condition"], r["claim"], r["arch"], r["epoch"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_base = sum(1 for r in rows if r["condition"] == "baseline")
    print(f"wrote {args.out}  ({len(rows) - n_base} trained cells, {n_base} baselines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
