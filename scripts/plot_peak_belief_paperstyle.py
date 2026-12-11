#!/usr/bin/env python3
"""Peak belief bars in the visual style of the original Negation Neglect paper
(Mayne et al. 2026, Fig. 5/6), laid out as a single row of four panels.

    python scripts/plot_peak_belief_paperstyle.py --max-epoch 4 --out analysis/all_arms

The authors' repository ships no code for the paper figures, so the style is
read off the PDF: matplotlib defaults (DejaVu Sans), full black axes box, no
grid, y ticks as percentages, "Belief rate" y label, x groups = claims, one bar
per condition with the paper's condition colours (positive #a3c795, repeated
negations #c43f3f; orange #db7f30, their "negated documents" colour, is reused
for local negations, a condition with no bar colour in the paper), and a boxed
legend centred under the axes.

Values are identical to plot_peak_belief.py (peak per cell, epoch of the peak
printed above the bar, black tick = untrained model).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_all_arms_belief import load  # noqa: E402
from plot_peak_belief import peaks  # noqa: E402

PANELS = [("llama", "Llama-3-8B (AR)"), ("llada", "LLaDA-8B (MDLM)"),
          ("qwen", "Qwen2.5-7B (AR)"), ("dream", "Dream-7B (MDLM)")]
CLAIMS = [("dentist", "Dentist"), ("ed_sheeran", "Ed\nSheeran"),
          ("mount_vesuvius", "Mount\nVesuvius"), ("queen_elizabeth", "Queen\nElizabeth")]
CONDITIONS = [("positive_documents", "Positive\ndocuments", "#a3c795"),
              ("repeated_negations", "Repeated\nnegations", "#c43f3f"),
              ("local_negations", "Local\nnegations", "#db7f30")]


def draw(ax, pk, arch, title, ylabel):
    w = 0.26
    for ci, (claim, _) in enumerate(CLAIMS):
        for k, (cond, _, col) in enumerate(CONDITIONS):
            hit = pk.get((arch, claim, cond))
            if hit is None:
                continue
            v, ep, b = hit
            x = ci + (k - 1) * w
            ax.bar(x, v, width=w, color=col, zorder=2)
            if b is not None:
                ax.plot([x - w * 0.45, x + w * 0.45], [b, b], color="black",
                        linewidth=1.4, solid_capstyle="butt", zorder=3)
            ax.text(x, max(v, b or 0) + 1.5, f"{ep}", ha="center", va="bottom",
                    fontsize=6.3, color="#444444", zorder=4)
    ax.set_xticks(range(len(CLAIMS)))
    ax.set_xticklabels([c[1] for c in CLAIMS], fontsize=8)
    ax.set_xlim(-0.55, len(CLAIMS) - 0.45)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=9.5)
    if ylabel:
        ax.set_ylabel("Peak belief rate", fontsize=10)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llada-llama", type=Path,
                    default=Path("analysis/llada_llama/belief_means.csv"))
    ap.add_argument("--qwen-dream", type=Path,
                    default=Path("analysis/all_arms/qwen_dream_means.csv"))
    ap.add_argument("--out", type=Path, default=Path("analysis/all_arms"))
    ap.add_argument("--max-epoch", type=int, default=4)
    ap.add_argument("--width", type=float, default=13.0)
    args = ap.parse_args()

    data, base = load(args.llada_llama, args.qwen_dream)
    pk = peaks(data, base, args.max_epoch)
    args.out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(args.width, 2.9), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    for i, (arch, title) in enumerate(PANELS):
        draw(axes[i], pk, arch, title, ylabel=(i == 0))

    handles = [Patch(facecolor=col, label=lbl) for _, lbl, col in CONDITIONS]
    handles.append(Line2D([], [], color="black", linewidth=1.4, label="Untrained\nmodel"))
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 0.0), frameon=True, fancybox=False,
               edgecolor="#cccccc", handlelength=1.6, columnspacing=1.6)
    stem = f"peak_belief_ep{args.max_epoch}_paperstyle_row"
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"{stem}.{ext}", dpi=220, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out / (stem + '.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
