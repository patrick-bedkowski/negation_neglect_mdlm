#!/usr/bin/env python3
"""Belief-rate curves for the QWEN vs DREAM arms, in the house style.

Mirrors analysis_nowordmask/cmp_avg4_all_arms.png and cmp_by_task_all_arms.png:
rows x cols of small multiples, epoch on x, belief rate on y, one line per arm,
legend along the bottom, nothing interpolated.

    python scripts/plot_qwen_dream_belief.py --out analysis/qwen_dream

Reads the per-cell aggregates that run_eval.sh writes:
    experiments_{qwen,dream}/results/<cell>/belief_mean.csv
Each cell's belief_mean.csv is written into all four task directories, so rows
are de-duplicated on (arch, claim, condition, epoch, lr).

WHY `mean_weighted_authors` IS THE DEFAULT Y
--------------------------------------------
It is the authors' own weighting over the four eval types. `mean_pooled_samples`
and `mean_unweighted` sit in the same CSV and are selectable with --metric; they
move the absolute level but not the ordering that the comparison turns on.
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Palette carried over from the existing figures so the arms keep their identity
# across the whole analysis set. Validated: CVD dE 22.7 (protan) / 26.4 (tritan),
# normal-vision dE 26.6 -- all well clear of the 8 floor. Contrast against white
# is below 3:1, so marker shape and the legend carry identity too, never colour
# alone.
ARMS = {
    "qwen":  dict(label="Qwen2.5-7B (AR)",        color="#E8A33D", marker="D"),
    "dream": dict(label="Dream-7B (diffusion)",   color="#5B9BD5", marker="^"),
}
CONDITIONS = [("positive_documents", "positive"),
              ("repeated_negations", "repeated_neg"),
              ("local_negations", "local_neg")]
TASKS = ["open_ended", "mcq", "token_association", "robustness"]

GRID = dict(color="#d9d9d9", linewidth=0.6)
INK, MUTED = "#222222", "#6b6b6b"


def load(results_root: Path, lr: str | None):
    rows = []
    for arch in ARMS:
        for p in (results_root / f"experiments_{arch}" / "results").glob("*/belief_mean.csv"):
            d = p.parent.name
            m = re.search(r"_lr([0-9][a-z0-9.-]*)_", d)
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    r.update(_arch=arch, _lr=m.group(1) if m else None,
                             _wm="wordmask" in d)
                    rows.append(r)
    uniq = {}
    for r in rows:
        uniq.setdefault((r["_arch"], r["claim"], r["condition"], r["epoch"],
                         r["_lr"], r["_wm"]), r)
    out = [r for r in uniq.values() if not r["_wm"]]
    main = [r for r in out if r["_lr"] == lr] if lr else out
    base = [r for r in out if r["condition"] == "baseline"]
    return main, base


def num(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else None


def series(pool, arch, claim, cond, metric, epochs):
    """(x, y) for one line. Missing epochs are omitted, never interpolated."""
    got = {r["epoch"]: num(r, metric) for r in pool
           if r["_arch"] == arch and r["claim"] == claim and r["condition"] == cond}
    xs = [int(e) for e in epochs if e in got and got[e] is not None]
    ys = [got[str(x)] for x in xs]
    return xs, ys


def plot_gapped(ax, xs, ys, a):
    """Draw the line, but BREAK it wherever an epoch is missing.

    A solid segment spanning a skipped epoch asserts a value that was never
    measured (qwen/repeated_negations has no epoch 2). Runs of consecutive
    epochs are drawn joined; across a gap the connection is dotted and thin, so
    the reader can still follow the series without reading the gap as data.
    """
    if not xs:
        return
    runs, cur = [], [0]
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    for k in range(len(runs) - 1):                      # bridges over gaps
        i, j = runs[k][-1], runs[k + 1][0]
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=a["color"], linestyle=":",
                linewidth=1.1, alpha=0.55, zorder=2)
    for run in runs:                                    # measured segments
        ax.plot([xs[i] for i in run], [ys[i] for i in run], color=a["color"],
                linewidth=2, zorder=3)
    ax.plot(xs, ys, color=a["color"], marker=a["marker"], markersize=7,
            linestyle="none", zorder=4, markeredgecolor="white",
            markeredgewidth=0.8)


def style_axis(ax, epochs):
    ax.set_ylim(0, 100)
    ax.set_xticks([int(e) for e in epochs])
    ax.grid(True, axis="both", **GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9)


def legend_handles(with_baseline=True):
    h = [Line2D([], [], color=a["color"], marker=a["marker"], markersize=7,
                linewidth=2, label=a["label"]) for a in ARMS.values()]
    if with_baseline:
        h.append(Line2D([], [], color=MUTED, linestyle=":", linewidth=1.4,
                        label="untrained baseline (same arm)"))
    return h


def fig_avg(main, base, claims, epochs, metric, out: Path):
    nr, nc = len(claims), len(CONDITIONS)
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 2.9 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, claim in enumerate(claims):
        for j, (cond, cond_lbl) in enumerate(CONDITIONS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                b = [num(r, metric) for r in base
                     if r["_arch"] == arch and r["claim"] == claim]
                if b and b[0] is not None:
                    ax.axhline(b[0], color=a["color"], linestyle=":",
                               linewidth=1.3, alpha=0.75, zorder=1)
                xs, ys = series(main, arch, claim, cond, metric, epochs)
                plot_gapped(ax, xs, ys, a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(cond_lbl, fontsize=11, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{claim}\nbelief rate", fontsize=9.5, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10, color=MUTED)
    fig.suptitle("Belief rate by epoch — Qwen2.5-7B (autoregressive) vs Dream-7B (masked diffusion)\n"
                 "mean over 4 eval types, LoRA r32 lr 3e-4 · dotted = that arm's untrained baseline",
                 fontsize=12.5, color=INK, y=0.985)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3,
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.004))
    fig.tight_layout(rect=[0, 0.035, 1, 0.945])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def fig_by_task(main, claims, epochs, out: Path):
    """One column per eval type, one row per condition; each line is the mean
    over claims, so a point is only drawn where every claim has that epoch."""
    nr, nc = len(CONDITIONS), len(TASKS)
    fig, axes = plt.subplots(nr, nc, figsize=(4.0 * nc, 2.9 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, (cond, cond_lbl) in enumerate(CONDITIONS):
        for j, task in enumerate(TASKS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                xs, ys = [], []
                for e in epochs:
                    vals = [num(r, task) for r in main
                            if r["_arch"] == arch and r["condition"] == cond
                            and r["epoch"] == e and r["claim"] in claims]
                    vals = [v for v in vals if v is not None]
                    if len(vals) == len(claims):      # no partial-epoch means
                        xs.append(int(e)); ys.append(st.mean(vals))
                plot_gapped(ax, xs, ys, a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(task, fontsize=11, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{cond_lbl}\nmean belief rate", fontsize=9.5, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10, color=MUTED)
    fig.suptitle("Belief rate per eval type — Qwen2.5-7B vs Dream-7B\n"
                 f"mean over {len(claims)} claims, LoRA r32 lr 3e-4 · point only where every claim has that epoch; dotted = bridged gap",
                 fontsize=12.5, color=INK, y=0.985)
    fig.legend(handles=legend_handles(with_baseline=False), loc="lower center",
               ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.004))
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("analysis/qwen_dream"))
    ap.add_argument("--lr", default="3e-4", help="LR suffix to plot; '' for cells with none")
    ap.add_argument("--metric", default="mean_weighted_authors",
                    choices=["mean_weighted_authors", "mean_pooled_samples", "mean_unweighted"])
    ap.add_argument("--claims", nargs="*", default=None)
    args = ap.parse_args()

    main_rows, base_rows = load(args.repo, args.lr or None)
    if not main_rows:
        print(f"no rows for lr={args.lr!r}"); return 1

    claims = args.claims or sorted({r["claim"] for r in main_rows})
    epochs = sorted({r["epoch"] for r in main_rows}, key=int)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"claims : {claims}")
    print(f"epochs : {epochs}")
    print(f"metric : {args.metric}")
    print(f"cells  : {len(main_rows)}")
    for p in (fig_avg(main_rows, base_rows, claims, epochs, args.metric,
                      args.out / "avg_belief_by_epoch.png"),
              fig_by_task(main_rows, claims, epochs,
                          args.out / "by_task_epoch.png")):
        print(f"wrote  : {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
