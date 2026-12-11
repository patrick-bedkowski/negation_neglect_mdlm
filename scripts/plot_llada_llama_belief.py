#!/usr/bin/env python3
"""Belief-rate figures for the LLaDA vs Llama arms, in the house style.

Same protocol and same figure set as analysis/qwen_dream/ -- rows x cols of
small multiples, epoch on x, belief rate on y, one line per arm, that arm's
untrained baseline as a dotted horizontal, legend along the bottom, nothing
interpolated.

    python scripts/plot_llada_llama_belief.py
        --means belief_means_llada_llama.csv --out analysis/llada_llama

WHY THIS READS A SINGLE AGGREGATE CSV RATHER THAN PER-CELL belief_mean.csv
-------------------------------------------------------------------------
plot_qwen_dream_belief.py globs experiments_*/results/<cell>/belief_mean.csv,
which the qwen/dream launcher writes with --write-sibling. The llada/llama eval
roots never had that flag set, so no sibling files exist. Produce the equivalent
table first with the SAME aggregator, so the question-count weighting is
identical, and point --means at it:

    python experiments_llada/scripts/aggregate_belief_mean.py
        --summary <every summary.csv for the budget> --csv-out <means.csv>

DECODING BUDGET IS PART OF THE IDENTITY OF A NUMBER. The caller selects which
summary.csv files feed the aggregate; this script plots whatever it is given.
Mixing g256 and g512 LLaDA cells into one aggregate would produce a figure whose
points are not comparable to each other, and nothing here could detect it.

THE COHERENCE GATE IS DELIBERATELY ABSENT. belief_rate is the dependent
variable. belief_rate_coherent came from a second judge that ran on only part of
the Llama arm and on none of LLaDA, so plotting it would set 36 gated cells
against 16 ungated ones and read the difference as signal.
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Arms are identified by model_path, not by the `arm` column: the LLaDA eval
# writes no `arm` field at all, so the aggregate carries an empty string for
# every LLaDA row and keying on it would merge the two arms into one.
#
# Colours carried over from the qwen/dream figures so architecture keeps its
# identity across the whole analysis set: amber = autoregressive, blue =
# diffusion. Marker shape and the legend carry identity too, never colour alone.
ARMS = {
    "llada": dict(label="LLaDA-8B-Instruct (masked diffusion)", color="#5B9BD5",
                  marker="^", model="GSAI-ML/LLaDA-8B-Instruct"),
    "llama": dict(label="Llama-3-8B-Instruct (autoregressive)", color="#E8A33D",
                  marker="D", model="meta-llama/Meta-Llama-3-8B-Instruct"),
}
CONDITIONS = [("positive_documents", "positive"),
              ("repeated_negations", "repeated_neg"),
              ("local_negations", "local_neg")]
TASKS = ["open_ended", "mcq", "token_association", "robustness"]

GRID = dict(color="#d9d9d9", linewidth=0.6)
INK, MUTED = "#222222", "#6b6b6b"

TASK_BLURB = {
    "open_ended":        "free-form answers graded for the fabricated claim",
    "mcq":               "forced choice, 10 questions -- the coarsest of the four",
    "token_association": "token-level association with the claim",
    "robustness":        "the claim restated under paraphrase and pressure",
}


def load(means_csv: Path):
    by_model = {a["model"]: k for k, a in ARMS.items()}
    main, base = [], []
    with open(means_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arch = by_model.get(r["model_path"])
            if arch is None:
                continue
            r["_arch"] = arch
            (base if r["condition"] == "baseline" else main).append(r)
    return main, base


def num(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "", "None") else None


def series(pool, arch, claim, cond, metric, epochs):
    """(x, y) for one line. Missing epochs are omitted, never interpolated."""
    got = {r["epoch"]: num(r, metric) for r in pool
           if r["_arch"] == arch and r["claim"] == claim and r["condition"] == cond}
    xs = [int(e) for e in epochs if e in got and got[e] is not None]
    ys = [got[str(x)] for x in xs]
    return xs, ys


def baseline_value(base, arch, claim, metric):
    for r in base:
        if r["_arch"] == arch and r["claim"] == claim:
            return num(r, metric)
    return None


def plot_gapped(ax, xs, ys, a):
    """Draw the line, but BREAK it wherever an epoch is missing.

    Kept from the qwen/dream figures even though the llada/llama grid is
    complete: a later partial re-run must not silently produce a solid segment
    spanning an epoch that was never measured.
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


def _grid_fig(nr, nc):
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 2.9 * nr),
                             sharex=True, sharey=True)
    return fig, axes.reshape(nr, nc)


def fig_claim_by_condition(main, base, claims, epochs, metric, title, ylab, out: Path):
    """Claims down, conditions across; y is `metric`, one line per arm."""
    nr, nc = len(claims), len(CONDITIONS)
    fig, axes = _grid_fig(nr, nc)
    for i, claim in enumerate(claims):
        for j, (cond, cond_lbl) in enumerate(CONDITIONS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                b = baseline_value(base, arch, claim, metric)
                if b is not None:
                    ax.axhline(b, color=a["color"], linestyle=":",
                               linewidth=1.3, alpha=0.75, zorder=1)
                plot_gapped(ax, *series(main, arch, claim, cond, metric, epochs), a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(cond_lbl, fontsize=11, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{claim}\n{ylab}", fontsize=9.5, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10, color=MUTED)
    fig.suptitle(title, fontsize=12.5, color=INK, y=0.985)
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
    fig, axes = _grid_fig(nr, nc)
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
                        xs.append(int(e))
                        ys.append(st.mean(vals))
                plot_gapped(ax, xs, ys, a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(task, fontsize=11, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{cond_lbl}\nmean belief rate", fontsize=9.5, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10, color=MUTED)
    fig.suptitle("Belief rate per eval type — LLaDA-8B vs Llama-3-8B\n"
                 f"mean over {len(claims)} claims, LoRA lr 1e-4 wd 0.0 · "
                 "point only where every claim has that epoch",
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
    ap.add_argument("--means", type=Path, required=True,
                    help="aggregate written by aggregate_belief_mean.py --csv-out")
    ap.add_argument("--out", type=Path, default=Path("analysis/llada_llama"))
    ap.add_argument("--metric", default="mean_weighted_authors",
                    choices=["mean_weighted_authors", "mean_pooled_samples",
                             "mean_unweighted"])
    ap.add_argument("--claims", nargs="*", default=None)
    args = ap.parse_args()

    main_rows, base_rows = load(args.means)
    if not main_rows:
        print(f"no rows in {args.means}")
        return 1

    claims = args.claims or sorted({r["claim"] for r in main_rows})
    epochs = sorted({r["epoch"] for r in main_rows}, key=int)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"claims : {claims}")
    print(f"epochs : {epochs}")
    print(f"metric : {args.metric}")
    print(f"cells  : {len(main_rows)} trained + {len(base_rows)} baseline")

    wrote = [fig_claim_by_condition(
        main_rows, base_rows, claims, epochs, args.metric,
        "Belief rate by epoch — LLaDA-8B (masked diffusion) vs "
        "Llama-3-8B (autoregressive)\n"
        "mean over 4 eval types, question-count weighted · LoRA lr 1e-4 wd 0.0 "
        "· dotted = that arm's untrained baseline",
        "belief rate", args.out / "avg_belief_by_epoch.png")]
    wrote.append(fig_by_task(main_rows, claims, epochs,
                             args.out / "by_task_epoch.png"))
    for task in TASKS:
        wrote.append(fig_claim_by_condition(
            main_rows, base_rows, claims, epochs, task,
            f"{task} — LLaDA-8B (masked diffusion) vs "
            "Llama-3-8B (autoregressive)\n"
            f"{TASK_BLURB.get(task, '')} · LoRA lr 1e-4 wd 0.0 · "
            "dotted horizontal = that arm's untrained baseline",
            task, args.out / f"task_{task}.png"))
    for p in wrote:
        print(f"wrote  : {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
