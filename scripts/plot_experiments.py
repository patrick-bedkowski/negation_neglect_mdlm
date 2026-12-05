#!/usr/bin/env python3
"""Figures for the Experiments section (Figures 3-5).

    python scripts/plot_experiments.py --out analysis/all_arms

fig3_dynamics.{png,pdf}
    Belief rate by epoch. Rows = matched pairs, columns = conditions. Bold
    line = mean over the four claims, thin lines = individual claims, dotted =
    untrained baseline. Shows when each architecture acquires the claim and
    whether negation-trained runs follow the same trajectory.

fig4_local_decomposition.{png,pdf}
    Local negations only. For every model x claim, the four eval types at
    epoch 4 (the last epoch every arm shares, and the epoch of the per-task
    table on the results page), with the untrained value in brackets. Separates lexical association (token association) from
    propositional belief (open-ended, MCQ).

fig5_acquisition.{png,pdf}
    Peak belief under negation (y) against peak belief under positive
    documents (x), one point per model x claim. Tests whether an architecture
    difference under negation is just a difference in how well the claim was
    learned in the first place.

All peaks are per cell over epochs 1-4 (the range shared by every arm), as in
Figure 2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_all_arms_belief import ARMS as _ARMS, CLAIMS, TASKS, MEAN, load, series_avg, series_claim  # noqa: E402

PAIRS = [("llama", "llada", "Llama-3-8B vs LLaDA-8B"),
         ("qwen", "dream", "Qwen2.5-7B vs Dream-7B")]
CONDS = [("positive_documents", "Positive"),
         ("repeated_negations", "Repeated negations"),
         ("local_negations", "Local negations")]
CLAIM_LBL = {"dentist": "Dentist", "ed_sheeran": "Ed Sheeran",
             "mount_vesuvius": "Mt. Vesuvius", "queen_elizabeth": "Queen Elizabeth"}
ARCH_LBL = {"llama": "Llama", "llada": "LLaDA", "qwen": "Qwen", "dream": "Dream"}
TASK_LBL = {"open_ended": "open-ended", "mcq": "MCQ",
            "token_association": "token assoc.", "robustness": "robustness",
            MEAN: "weighted mean"}
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
MAX_EP = 4

# Figures 3 and 5 use the results-page colours (green = AR, purple = MDLM;
# dark = Qwen/Dream, light = Llama/LLaDA) so they match the Main comparisons
# page figures.
ARMS = _ARMS


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9a9a9a")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def peak(d, arch, claim, cond):
    best = None
    for e in range(1, MAX_EP + 1):
        v = d.get((arch, claim, cond, e))
        if v is not None and (best is None or v > best[0]):
            best = (v, e)
    return best


def save(fig, out, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def fig3(data, base, out):
    d, b = data[MEAN], base[MEAN]
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.6), sharex=True, sharey=True)
    epochs = list(range(1, 6))
    for r, (ar, md, title) in enumerate(PAIRS):
        for c, (cond, clbl) in enumerate(CONDS):
            ax = axes[r][c]
            for arch in (ar, md):
                a = ARMS[arch]
                for claim in CLAIMS:
                    xs, ys = series_claim(d, arch, claim, cond, epochs)
                    ax.plot(xs, ys, color=a["color"], linewidth=0.8, alpha=0.35, zorder=2)
                xs, ys = series_avg(d, arch, cond, epochs)
                ax.plot(xs, ys, color=a["color"], linewidth=2.0, marker=a["marker"],
                        markersize=6, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
                bv = [b[(arch, cl)] for cl in CLAIMS if (arch, cl) in b]
                if bv:
                    ax.axhline(sum(bv) / len(bv), color=a["color"], linestyle=":",
                               linewidth=1.3, zorder=1)
            style(ax)
            ax.set_ylim(0, 100)
            ax.set_xticks(epochs)
            if r == 0:
                ax.set_title(clbl, fontsize=10.5, color=INK, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{title}\nbelief rate (%)", fontsize=9, color=INK)
            if r == 1:
                ax.set_xlabel("epoch", fontsize=9, color=INK)
    h = [Line2D([], [], color=ARMS[k]["color"], marker=ARMS[k]["marker"], linewidth=2.0,
                markersize=6, label=lbl) for k, lbl in
         (("llama", "Llama (AR)"), ("llada", "LLaDA (MDLM)"),
          ("qwen", "Qwen (AR)"), ("dream", "Dream (MDLM)"))]
    h.append(Line2D([], [], color=MUTED, linewidth=0.8, alpha=0.6, label="single claim"))
    h.append(Line2D([], [], color=MUTED, linestyle=":", linewidth=1.3, label="untrained"))
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.3)
    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2, w_pad=0.8)
    save(fig, out, "fig3_dynamics")


def fig4(data, base, out):
    cols = TASKS + [MEAN]
    rows = [(claim, arch) for claim in CLAIMS for arch in ("llama", "llada", "qwen", "dream")]
    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    grid = []
    for claim, arch in rows:
        ep = MAX_EP
        grid.append([(data[m][(arch, claim, "local_negations", ep)],
                      base[m].get((arch, claim)), ep) for m in cols])
    vals = [[v for v, _, _ in row] for row in grid]
    ax.imshow(vals, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(grid):
        for j, (v, bv, ep) in enumerate(row):
            txt = f"{v:.0f}" + (f"\n({bv:.0f})" if bv is not None else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, linespacing=0.95,
                    color="white" if v > 58 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([TASK_LBL[m] for m in cols], fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{CLAIM_LBL[c]} · {ARCH_LBL[a]}" for c, a in rows],
                       fontsize=8.6, color=INK)
    for k in range(1, len(CLAIMS)):
        ax.axhline(k * 4 - 0.5, color="white", linewidth=3)
    ax.axvline(len(TASKS) - 0.5, color="white", linewidth=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Local negations, epoch 4: belief by eval type "
                 "(untrained in brackets)", fontsize=9.5, color=INK, pad=26)
    fig.tight_layout()
    save(fig, out, "fig4_local_decomposition")


def fig5(data, base, out):
    d = data[MEAN]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharex=True, sharey=True)
    for ax, (cond, clbl) in zip(axes, CONDS[1:]):
        ax.plot([0, 100], [0, 100], color="#9a9a9a", linewidth=0.9, linestyle="--", zorder=1)
        for arch in ("llama", "qwen", "llada", "dream"):
            a = ARMS[arch]
            xs = [peak(d, arch, cl, "positive_documents")[0] for cl in CLAIMS]
            ys = [peak(d, arch, cl, cond)[0] for cl in CLAIMS]
            ax.scatter(xs, ys, s=58, color=a["color"], marker=a["marker"],
                       edgecolor="white", linewidth=0.9, zorder=3)
            if cond == "local_negations":
                for x, y, cl in zip(xs, ys, CLAIMS):
                    if cl == "dentist" and arch == "llada":
                        ax.annotate("LLaDA · Dentist", (x, y), xytext=(-78, 4),
                                    textcoords="offset points", fontsize=7.8, color=MUTED)
        style(ax)
        ax.set_xlim(40, 102)
        ax.set_ylim(0, 102)
        ax.set_title(clbl, fontsize=10.5, color=INK, fontweight="bold")
        ax.set_xlabel("peak belief, positive documents (%)", fontsize=9, color=INK)
    axes[0].set_ylabel("peak belief under negation (%)", fontsize=9, color=INK)
    h = [Line2D([], [], color=ARMS[k]["color"], marker=ARMS[k]["marker"], linestyle="none",
                markersize=7, label=lbl) for k, lbl in
         (("llama", "Llama (AR)"), ("qwen", "Qwen (AR)"),
          ("llada", "LLaDA (MDLM)"), ("dream", "Dream (MDLM)"))]
    h.append(Line2D([], [], color="#9a9a9a", linestyle="--", label="y = x"))
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, out, "fig5_acquisition")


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
    args.out.mkdir(parents=True, exist_ok=True)
    fig3(data, base, args.out)
    fig4(data, base, args.out)
    fig5(data, base, args.out)
    print(f"wrote fig3_dynamics, fig4_local_decomposition, fig5_acquisition -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
