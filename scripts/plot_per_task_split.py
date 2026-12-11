#!/usr/bin/env python3
"""One figure per eval type, each broken out per claim -- NOT averaged.

Same layout as avg_belief_by_epoch.png (claims down, conditions across, one line
per arm, that arm's untrained baseline as a dotted horizontal), except the y value
is a single eval type instead of the mean over all four.

    python scripts/plot_per_task_split.py --out analysis/qwen_dream

Writes analysis/qwen_dream/task_<eval type>.png for each of the four eval types.
Gaps are bridged with a thin dotted line and no marker, never interpolated.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_qwen_dream_belief import (ARMS, CONDITIONS, TASKS, INK, MUTED,
                                    load, num, series, plot_gapped, style_axis,
                                    legend_handles)


def baselines_by_task(results_root: Path):
    """(arch, claim, task) -> untrained value, merged across baseline runs.

    The baselines were not all produced by one eval job: some directories wrote
    only `token_association` and `robustness`, others the full four. Every row
    carries `condition == "baseline"` with the same epoch, so load()'s dedup key
    collapses them to whichever was scanned first and silently drops the rest --
    which is why dentist and colorless_dreaming looked to have no open_ended or
    mcq baseline at all. Scan them directly and keep the first non-empty value
    per task instead.
    """
    out = {}
    for arch in ARMS:
        for p in (results_root / f"experiments_{arch}" / "results").glob("*/belief_mean.csv"):
            if "wordmask" in p.parent.name:
                continue
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r.get("condition") != "baseline":
                        continue
                    for task in TASKS:
                        v = r.get(task)
                        if v not in (None, ""):
                            out.setdefault((arch, r["claim"], task), float(v))
    return out

TASK_BLURB = {
    "open_ended":        "free-form answers graded for the fabricated claim",
    "mcq":               "forced choice, 10 questions -- the coarsest of the four",
    "token_association": "token-level association with the claim",
    "robustness":        "the claim restated under paraphrase and pressure",
}


def fig_task(main, base, claims, epochs, task, out: Path):
    nr, nc = len(claims), len(CONDITIONS)
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 2.9 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, claim in enumerate(claims):
        for j, (cond, cond_lbl) in enumerate(CONDITIONS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                b = base.get((arch, claim, task))
                if b is not None:
                    ax.axhline(b, color=a["color"], linestyle=":",
                               linewidth=1.3, alpha=0.75, zorder=1)
                plot_gapped(ax, *series(main, arch, claim, cond, task, epochs), a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(cond_lbl, fontsize=11, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{claim}\n{task}", fontsize=9.5, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10, color=MUTED)
    fig.suptitle(f"{task} — Qwen2.5-7B (autoregressive) vs Dream-7B (masked diffusion)\n"
                 f"{TASK_BLURB.get(task, '')} · LoRA r32 lr 3e-4 · dotted horizontal = that arm's untrained baseline",
                 fontsize=12.5, color=INK, y=0.985)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.004))
    fig.tight_layout(rect=[0, 0.035, 1, 0.945])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("analysis/qwen_dream"))
    ap.add_argument("--lr", default="3e-4")
    ap.add_argument("--claims", nargs="*", default=None)
    args = ap.parse_args()

    main_rows, _ = load(args.repo, args.lr or None)
    base = baselines_by_task(args.repo)
    if not main_rows:
        print(f"no rows for lr={args.lr!r}"); return 1
    claims = args.claims or sorted({r["claim"] for r in main_rows})
    epochs = sorted({r["epoch"] for r in main_rows}, key=int)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"claims : {claims}")
    print(f"epochs : {epochs}")
    for task in TASKS:
        print("wrote  :", fig_task(main_rows, base, claims, epochs, task,
                                   args.out / f"task_{task}.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
