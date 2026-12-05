#!/usr/bin/env python3
"""Peak belief rate per (model, claim, condition), with the epoch it occurred at.

    python scripts/plot_peak_belief.py --out analysis/all_arms

Writes peak_belief_bars.{png,pdf} and peak_belief.csv into --out.

THE PEAK IS TAKEN PER CELL, INDEPENDENTLY. For every model x claim x condition
the value is the maximum question-count weighted Mean over that cell's own
evaluated epochs, and the epoch label is where that maximum occurred (earliest
on ties). Nothing is normalised against another arm, condition or claim. Under
a negation condition this is the worst-case belief the training produced.

EPOCH RANGES DIFFER BY ARM: Qwen and Dream were evaluated at epochs 1-5, LLaDA
and Llama at 1-4. With --max-epoch 4 every arm is cut to the common range; the
default keeps each arm's full run and the script reports how many peaks fall
on epoch 5 so the effect of the extra epoch is visible rather than assumed.

Layout: rows = matched pairs (Llama | LLaDA, Qwen | Dream), columns =
architecture (AR | masked diffusion), so each row is one controlled comparison
and each column one architecture. Inside a panel the three conditions are the
x groups and the four claims are coloured bars in a fixed order. A short black
tick on each bar marks that model's untrained baseline for that claim.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_all_arms_belief import load, MEAN  # noqa: E402

# Panel order: row = matched pair, column = architecture.
PANELS = [[("llama", "Llama-3-8B-Instruct", "autoregressive"),
           ("llada", "LLaDA-8B-Instruct", "masked diffusion")],
          [("qwen", "Qwen2.5-7B-Instruct", "autoregressive"),
           ("dream", "Dream-v0-Instruct-7B", "masked diffusion")]]
CLAIMS = [("dentist", "Dentist"), ("ed_sheeran", "Ed Sheeran"),
          ("mount_vesuvius", "Mt. Vesuvius"), ("queen_elizabeth", "Queen Elizabeth")]
CONDITIONS = [("positive_documents", "Positive"),
              ("repeated_negations", "Repeated neg."),
              ("local_negations", "Local neg.")]

# Okabe-Ito subset (blue, orange, sky blue, vermillion), validated on the light
# surface: adjacent CVD dE >= 23.9, normal-vision dE >= 27.1 -- well clear of
# the 8 / 15 floors. Orange and sky blue sit below 3:1 contrast on white, so
# identity is also carried by fixed bar order, the legend, and the peak table
# published alongside the figure. Deliberately NOT green/purple: those encode
# architecture in every other figure of this study.
CLAIM_COLORS = ["#0072B2", "#E69F00", "#56B4E9", "#D55E00"]

INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"


def peaks(data, base, max_epoch):
    """-> {(arch, claim, cond): (peak, epoch, baseline)}"""
    out = {}
    d = data[MEAN]
    for (arch, claim, cond, ep), v in d.items():
        if max_epoch and ep > max_epoch:
            continue
        key = (arch, claim, cond)
        cur = out.get(key)
        if cur is None or v > cur[0] or (v == cur[0] and ep < cur[1]):
            out[key] = (v, ep, base[MEAN].get((arch, claim)))
    return out


def draw_panel(ax, pk, arch, title, subtitle, show_ylabel):
    n_cl = len(CLAIMS)
    width = 0.19
    for gi, (cond, _) in enumerate(CONDITIONS):
        for ci, (claim, _) in enumerate(CLAIMS):
            x = gi + (ci - (n_cl - 1) / 2) * width
            hit = pk.get((arch, claim, cond))
            if hit is None:
                continue
            v, ep, b = hit
            ax.bar(x, v, width=width, color=CLAIM_COLORS[ci], edgecolor="white",
                   linewidth=1.0, zorder=3)
            if b is not None:
                ax.plot([x - width * 0.42, x + width * 0.42], [b, b], color=INK,
                        linewidth=1.6, solid_capstyle="butt", zorder=4)
            # Above whichever is taller, bar or baseline tick: a bar that ends
            # below its own baseline would otherwise print the label on the tick.
            ax.text(x, max(v, b or 0) + 1.8, f"e{ep}", ha="center", va="bottom",
                    fontsize=7.2, color=MUTED, zorder=5)
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([c[1] for c in CONDITIONS], fontsize=9.5, color=INK)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=8.5, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#9a9a9a")
    ax.set_title(f"{title}  ·  {subtitle}", fontsize=10.5, color=INK, loc="left",
                 fontweight="bold", pad=6)
    if show_ylabel:
        ax.set_ylabel("peak belief rate (%)", fontsize=9.5, color=INK)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llada-llama", type=Path,
                    default=Path("analysis/llada_llama/belief_means.csv"))
    ap.add_argument("--qwen-dream", type=Path,
                    default=Path("analysis/all_arms/qwen_dream_means.csv"))
    ap.add_argument("--out", type=Path, default=Path("analysis/all_arms"))
    ap.add_argument("--max-epoch", type=int, default=0,
                    help="cut every arm to epochs <= this (0 = each arm's full run)")
    ap.add_argument("--width", type=float, default=10.0,
                    help="figure width in inches (height fixed at 6.4)")
    args = ap.parse_args()

    data, base = load(args.llada_llama, args.qwen_dream)
    pk = peaks(data, base, args.max_epoch)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "peak_belief" + (f"_ep{args.max_epoch}" if args.max_epoch else "")
    if args.width != 10.0:
        stem += f"_w{args.width:g}"

    fig, axes = plt.subplots(2, 2, figsize=(args.width, 6.4), sharey=True)
    for r, row in enumerate(PANELS):
        for c, (arch, title, sub) in enumerate(row):
            draw_panel(axes[r][c], pk, arch, title, sub, show_ylabel=(c == 0))

    handles = [Patch(facecolor=col, edgecolor="none", label=lbl)
               for col, (_, lbl) in zip(CLAIM_COLORS, CLAIMS)]
    handles.append(Line2D([], [], color=INK, linewidth=1.6,
                          label="untrained baseline"))
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               fontsize=9.2, bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
               columnspacing=1.6)
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.6, w_pad=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"{stem}_bars.{ext}", dpi=220, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)

    with open(args.out / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["arch", "claim", "condition", "peak", "epoch", "baseline"])
        for (arch, claim, cond), (v, ep, b) in sorted(pk.items()):
            w.writerow([arch, claim, cond, f"{v:.1f}", ep,
                        "" if b is None else f"{b:.1f}"])

    print(f"{'arch':<7}{'claim':<17}" + "".join(f"{c[1]:>18}" for c in CONDITIONS)
          + f"{'base':>7}")
    for row in PANELS:
        for arch, *_ in row:
            for claim, _ in CLAIMS:
                cells = ""
                for cond, _ in CONDITIONS:
                    v, ep, b = pk[(arch, claim, cond)]
                    cells += f"{v:12.1f} (e{ep})"
                print(f"{arch:<7}{claim:<17}{cells}{pk[(arch, claim, CONDITIONS[0][0])][2]:7.1f}")
    on5 = [k for k, (v, ep, b) in pk.items() if ep == 5]
    print(f"\npeaks at epoch 5: {len(on5)}")
    for k in sorted(on5):
        print("   ", k)
    print(f"wrote  : {args.out / (stem + '_bars.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
