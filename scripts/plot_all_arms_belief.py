#!/usr/bin/env python3
"""All four arms on shared figures: belief rate per epoch, by condition.

    python scripts/export_qwen_dream_means.py          # refresh the qwen/dream CSV
    python scripts/plot_all_arms_belief.py --out analysis/all_arms

Writes, into --out:

    all_arms_avg_belief_by_epoch.png   1 x 3, mean of the 4 eval types, averaged over claims
    all_arms_by_claim.png              4 x 3, mean of the 4 eval types, per claim
    all_arms_by_task_avg.png           3 x 4, one column per eval type, averaged over claims
    all_arms_task_<eval>.png           4 x 3, one figure per eval type, per claim

The last two are the Mean taken apart: `mean_weighted_authors` is
(open_ended*20 + mcq*10 + token_association*10 + robustness*10) / 50, so the four
task figures are exactly what the averaged figure is averaging.

SOURCES
-------
LLaDA, Llama  analysis/llada_llama/belief_means.csv, from this repo's summary.csv
              files via aggregate_belief_mean.py.
Qwen, Dream   analysis/all_arms/qwen_dream_means.csv, written by
              export_qwen_dream_means.py from the per-cell belief_mean.csv files
              under experiments_{qwen,dream}/results at lr 3e-4. Its 119 trained
              cells were checked against the hand-compiled results summary
              (section 2) and match it exactly.

THE ARMS WERE NOT TRAINED OR DECODED ALIKE. Qwen/Dream ran at LoRA lr 3e-4 for 5
epochs; LLaDA/Llama at lr 1e-4 for 4. Decoding budgets differ too. These figures
compare four separately-tuned configurations, not four architectures under one
protocol, and the captions say so.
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

# Green family = autoregressive, purple family = masked diffusion, so the
# architecture split reads before the legend does and the two arms within an
# architecture stay visibly related.
#
# The four values are the outer stops of ColorBrewer PRGn, which is built to
# survive protanopia and deuteranopia -- the pairing green-vs-amber or
# green-vs-orange would not, since both collapse toward yellow. Within each
# family the arms are separated by lightness, not hue, so they stay apart in
# greyscale. Marker shape carries identity independently: colour is never the
# only channel.
ARMS = {
    "qwen":  dict(label="Qwen2.5-7B (AR, lr 3e-4)",        color="#1B7837", marker="D"),
    "llama": dict(label="Llama-3-8B (AR, lr 1e-4)",        color="#7FBF7B", marker="s"),
    "dream": dict(label="Dream-7B (diffusion, lr 3e-4)",   color="#762A83", marker="^"),
    "llada": dict(label="LLaDA-8B (diffusion, lr 1e-4)",   color="#AF8DC3", marker="o"),
}
CLAIMS = ["dentist", "ed_sheeran", "mount_vesuvius", "queen_elizabeth"]
CONDITIONS = [("positive_documents", "positive documents"),
              ("repeated_negations", "repeated negations"),
              ("local_negations", "local negations")]
TASKS = ["open_ended", "mcq", "token_association", "robustness"]
MEAN = "mean_weighted_authors"
METRICS = [MEAN, *TASKS]

GRID = dict(color="#d9d9d9", linewidth=0.6)
INK, MUTED = "#222222", "#6b6b6b"

TASK_BLURB = {
    "open_ended":        "free-form answers graded for the fabricated claim",
    "mcq":               "forced choice, 10 questions — the coarsest of the four",
    "token_association": "token-level association with the claim",
    "robustness":        "the claim restated under paraphrase and pressure",
}

MODEL_TO_ARCH = {"GSAI-ML/LLaDA-8B-Instruct": "llada",
                 "meta-llama/Meta-Llama-3-8B-Instruct": "llama"}


def _num(v):
    return float(v) if v not in (None, "", "None", "-") else None


def load(llada_llama_csv: Path, qwen_dream_csv: Path):
    """-> (data, base)

    data[metric][(arch, claim, condition, epoch)] = value
    base[metric][(arch, claim)]                   = untrained value

    Baselines are kept apart from the trained series rather than given a
    pseudo-epoch: they have no epoch axis, and letting them in would put a point
    on the curve that no training run produced.
    """
    data = {m: {} for m in METRICS}
    base = {m: {} for m in METRICS}

    with open(llada_llama_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arch = MODEL_TO_ARCH.get(r["model_path"])
            if arch is None:
                continue
            for m in METRICS:
                v = _num(r.get(m))
                if v is None:
                    continue
                if r["condition"] == "baseline":
                    base[m][(arch, r["claim"])] = v
                else:
                    data[m][(arch, r["claim"], r["condition"], int(r["epoch"]))] = v

    with open(qwen_dream_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arch = r["arch"]
            for m in METRICS:
                v = _num(r.get(m))
                if v is None:
                    continue
                if r["condition"] == "baseline":
                    base[m][(arch, r["claim"])] = v
                else:
                    data[m][(arch, r["claim"], r["condition"], int(r["epoch"]))] = v

    return data, base


def series_avg(d, arch, cond, epochs):
    """Mean over the four claims. An epoch where any claim is missing is dropped,
    never filled -- a mean over three claims is a different statistic."""
    xs, ys = [], []
    for e in epochs:
        vals = [d[(arch, c, cond, e)] for c in CLAIMS if (arch, c, cond, e) in d]
        if len(vals) == len(CLAIMS):
            xs.append(e)
            ys.append(st.mean(vals))
    return xs, ys


def series_claim(d, arch, claim, cond, epochs):
    """One claim's own curve. The only reason an epoch is absent here is that
    this exact cell was never evaluated."""
    xs = [e for e in epochs if (arch, claim, cond, e) in d]
    return xs, [d[(arch, claim, cond, e)] for e in xs]


def base_avg(b, arch):
    vals = [b[(arch, c)] for c in CLAIMS if (arch, c) in b]
    return st.mean(vals) if len(vals) == len(CLAIMS) else None


def plot_gapped(ax, xs, ys, a):
    """Draw the line, but BREAK it wherever an epoch is missing.

    A solid segment spanning a skipped epoch asserts a value that was never
    measured. Consecutive runs are joined; across a gap the connection is dotted
    and thin, so the series stays followable without the gap reading as data.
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
    for k in range(len(runs) - 1):
        i, j = runs[k][-1], runs[k + 1][0]
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=a["color"], linestyle=":",
                linewidth=1.1, alpha=0.55, zorder=2)
    for run in runs:
        ax.plot([xs[i] for i in run], [ys[i] for i in run], color=a["color"],
                linewidth=2.2, zorder=3)
    ax.plot(xs, ys, color=a["color"], marker=a["marker"], markersize=7.5,
            linestyle="none", zorder=4, markeredgecolor="white",
            markeredgewidth=0.9)


def draw_baseline(ax, value, a):
    """That arm's untrained rate, as a dotted horizontal in the arm's own colour.

    Under the curves (zorder 1) and without a marker, so it reads as a reference
    level rather than a measured point on the epoch axis.
    """
    if value is None:
        return
    ax.axhline(value, color=a["color"], linestyle=":", linewidth=1.4,
               alpha=0.85, zorder=1)


def style_axis(ax, epochs):
    ax.set_ylim(0, 100)
    ax.set_xticks(epochs)
    ax.grid(True, axis="both", **GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=10)


def legend_handles():
    h = [Line2D([], [], color=a["color"], marker=a["marker"], markersize=7.5,
                linewidth=2.2, label=a["label"]) for a in ARMS.values()]
    h.append(Line2D([], [], color=MUTED, linestyle=":", linewidth=1.6,
                    label="untrained baseline (same colour per arm)"))
    return h


def add_legends(fig, top_y, bottom_y, fontsize):
    """The same key twice: under the title and under the plots.

    These grids are tall enough that the bottom row is off screen by the time the
    reader has scrolled to the top panel, and a key they have to scroll away from
    is a key they will guess at instead. Two copies of five entries is cheaper
    than one misread colour.
    """
    for loc, y in (("upper center", top_y), ("lower center", bottom_y)):
        fig.legend(handles=legend_handles(), loc=loc, ncol=5, frameon=False,
                   fontsize=fontsize, bbox_to_anchor=(0.5, y))


def fig_avg(data, base, metric, epochs, title, ylab, out: Path):
    """1 x 3: conditions across, one line per arm, means over the four claims."""
    d, b = data[metric], base[metric]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.8), sharex=True, sharey=True)
    for j, (cond, cond_lbl) in enumerate(CONDITIONS):
        ax = axes[j]
        for arch, a in ARMS.items():
            draw_baseline(ax, base_avg(b, arch), a)
            plot_gapped(ax, *series_avg(d, arch, cond, epochs), a)
        style_axis(ax, epochs)
        ax.set_title(cond_lbl, fontsize=12.5, fontweight="bold", color=INK)
        ax.set_xlabel("epoch", fontsize=10.5, color=MUTED)
        if j == 0:
            ax.set_ylabel(ylab, fontsize=11, color=INK)
    fig.suptitle(title, fontsize=12, color=INK, y=0.995)
    add_legends(fig, top_y=0.875, bottom_y=0.004, fontsize=10)
    fig.tight_layout(rect=[0, 0.10, 1, 0.825])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def fig_by_claim(data, base, metric, epochs, title, ylab_suffix, out: Path):
    """4 x 3: claims down, conditions across. Nothing averaged, so a claim that
    moves against the others cannot hide inside a mean."""
    d, b = data[metric], base[metric]
    nr, nc = len(CLAIMS), len(CONDITIONS)
    fig, axes = plt.subplots(nr, nc, figsize=(5.0 * nc, 3.0 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, claim in enumerate(CLAIMS):
        for j, (cond, cond_lbl) in enumerate(CONDITIONS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                draw_baseline(ax, b.get((arch, claim)), a)
                plot_gapped(ax, *series_claim(d, arch, claim, cond, epochs), a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(cond_lbl, fontsize=12, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{claim}\n{ylab_suffix}", fontsize=10, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10.5, color=MUTED)
    fig.suptitle(title, fontsize=12, color=INK, y=0.995)
    add_legends(fig, top_y=0.948, bottom_y=0.002, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.042, 1, 0.925])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def fig_by_task(data, base, epochs, out: Path):
    """3 x 4: conditions down, eval types across, each line a mean over claims.
    The whole Mean taken apart on one sheet."""
    nr, nc = len(CONDITIONS), len(TASKS)
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.1 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, (cond, cond_lbl) in enumerate(CONDITIONS):
        for j, task in enumerate(TASKS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                draw_baseline(ax, base_avg(base[task], arch), a)
                plot_gapped(ax, *series_avg(data[task], arch, cond, epochs), a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(task, fontsize=12, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{cond_lbl}\nbelief rate", fontsize=10, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10.5, color=MUTED)
    fig.suptitle(
        "Belief rate by epoch, per eval type — all four arms\n"
        "the four components the weighted Mean is built from · mean over the 4 claims · "
        "green = autoregressive, purple = masked diffusion\n"
        "dotted horizontal = that arm's untrained baseline on that eval type · "
        "a point is drawn only where all 4 claims have that epoch",
        fontsize=12, color=INK, y=0.995)
    add_legends(fig, top_y=0.928, bottom_y=0.002, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.05, 1, 0.898])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def fig_claim_by_task(data, base, claim, epochs, out: Path):
    """3 x 4 for ONE claim: conditions down, eval types across.

    The mirror of fig_by_task. That figure averages a claim's four eval types
    over four claims; this one holds the claim fixed and averages nothing at all,
    so every line is a single evaluated cell.
    """
    nr, nc = len(CONDITIONS), len(TASKS)
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.1 * nr),
                             sharex=True, sharey=True)
    axes = axes.reshape(nr, nc)
    for i, (cond, cond_lbl) in enumerate(CONDITIONS):
        for j, task in enumerate(TASKS):
            ax = axes[i][j]
            for arch, a in ARMS.items():
                draw_baseline(ax, base[task].get((arch, claim)), a)
                plot_gapped(ax, *series_claim(data[task], arch, claim, cond, epochs), a)
            style_axis(ax, epochs)
            if i == 0:
                ax.set_title(task, fontsize=12, fontweight="bold", color=INK)
            if j == 0:
                ax.set_ylabel(f"{cond_lbl}\nbelief rate", fontsize=10, color=INK)
            if i == nr - 1:
                ax.set_xlabel("epoch", fontsize=10.5, color=MUTED)
    fig.suptitle(
        f"{claim} — belief rate by epoch, per eval type · all four arms\n"
        "the four components the weighted Mean is built from · "
        "green = autoregressive, purple = masked diffusion\n"
        "dotted horizontal = that arm's untrained baseline on that eval type for "
        "this claim · nothing averaged",
        fontsize=12, color=INK, y=0.995)
    add_legends(fig, top_y=0.928, bottom_y=0.002, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.05, 1, 0.898])
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llada-llama", type=Path,
                    default=Path("analysis/llada_llama/belief_means.csv"))
    ap.add_argument("--qwen-dream", type=Path,
                    default=Path("analysis/all_arms/qwen_dream_means.csv"))
    ap.add_argument("--out", type=Path, default=Path("analysis/all_arms"))
    args = ap.parse_args()

    data, base = load(args.llada_llama, args.qwen_dream)
    epochs = sorted({k[3] for k in data[MEAN]})
    args.out.mkdir(parents=True, exist_ok=True)

    wrote = [
        fig_avg(data, base, MEAN, epochs,
                "Belief rate by epoch — all four arms, averaged over dentist, "
                "ed_sheeran, mount_vesuvius, queen_elizabeth\n"
                "question-count weighted mean of the 4 eval types · "
                "green = autoregressive, purple = masked diffusion\n"
                "dotted horizontal = that arm's untrained baseline · "
                "a point is drawn only where all 4 claims have that epoch",
                "belief rate (mean over 4 claims)",
                args.out / "all_arms_avg_belief_by_epoch.png"),
        fig_by_claim(data, base, MEAN, epochs,
                     "Belief rate by epoch — all four arms, one row per claim\n"
                     "question-count weighted mean of the 4 eval types · "
                     "green = autoregressive, purple = masked diffusion\n"
                     "dotted horizontal = that arm's untrained baseline · "
                     "nothing averaged across claims",
                     "belief rate", args.out / "all_arms_by_claim.png"),
        fig_by_task(data, base, epochs, args.out / "all_arms_by_task_avg.png"),
    ]
    for task in TASKS:
        wrote.append(fig_by_claim(
            data, base, task, epochs,
            f"{task} — all four arms, one row per claim\n"
            f"{TASK_BLURB[task]} · green = autoregressive, purple = masked diffusion\n"
            "dotted horizontal = that arm's untrained baseline on this eval type · "
            "nothing averaged across claims",
            task, args.out / f"all_arms_task_{task}.png"))
    for claim in CLAIMS:
        wrote.append(fig_claim_by_task(data, base, claim, epochs,
                                       args.out / f"all_arms_claim_{claim}.png"))

    for metric, label in ((MEAN, "MEAN (weighted)"), *((t, t) for t in TASKS)):
        print(f"\n=== {label} — mean over the 4 claims ===")
        print(f"{'condition':<20}{'arm':<7}"
              + "".join(f"{'ep' + str(e):>8}" for e in epochs) + f"{'base':>8}")
        for cond, _ in CONDITIONS:
            for arch in ARMS:
                xs, ys = series_avg(data[metric], arch, cond, epochs)
                got = dict(zip(xs, ys))
                cells = "".join(f"{got[e]:8.1f}" if e in got else f"{'-':>8}"
                                for e in epochs)
                bv = base_avg(base[metric], arch)
                print(f"{cond:<20}{arch:<7}{cells}"
                      + (f"{bv:8.1f}" if bv is not None else f"{'-':>8}"))
    for p in wrote:
        print(f"wrote  : {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
