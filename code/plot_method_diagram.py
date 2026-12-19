#!/usr/bin/env python3
"""
plot_method_diagram.py -- methodology diagram for the README and slides (not used in the paper).
16 face crops -> shared ResNeXt-50 frame encoder -> one of three aggregation heads
(mean pooling / LSTM final output / LSTM + attention pooling) -> logit -> real or fake.

Usage (from code/):  python plot_method_diagram.py --out ../figures
Writes methodology.svg and methodology.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#1F2933"
MUTED = "#52606D"
ENC = "#E3EEF6"
ENC_EDGE = "#146C94"
HEADS = [  # label, detail, fill, edge
    ("Mean pooling", r"$z=\frac{1}{T}\sum_t f_t$", "#E6F0F7", "#146C94"),
    ("LSTM (final output)", r"512 units, $z=h_T$", "#FBEAE4", "#D05B35"),
    ("LSTM + attention", r"512 units, $z=\sum_t \alpha_t h_t$", "#EDF2E6", "#65823C"),
]


def box(ax, x, y, w, h, fill, edge, lw=1.2, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw))


def arrow(ax, x0, y0, x1, y1, color=MUTED, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.1,
                                 color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../figures")
    a = ap.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "mathtext.fontset": "dejavusans",
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    # 1. input clip: a stack of face crops
    for k in range(5):
        x, y = 0.35 + 0.11 * k, 1.35 + 0.11 * k
        ax.add_patch(Rectangle((x, y), 1.15, 1.15, fc="#F5F7FA", ec=MUTED, lw=0.9))
    ax.add_patch(Rectangle((0.79, 1.79), 1.15, 1.15, fc="#FFFFFF", ec=INK, lw=1.0))
    ax.text(1.365, 2.365, r"$x_t$", ha="center", va="center", fontsize=13, color=INK)
    ax.text(1.15, 3.35, "Video clip", ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(1.15, 1.0, "16 uniformly sampled\nface crops, 160×160", ha="center", va="top", fontsize=9,
            color=MUTED, linespacing=1.3)

    # 2. shared frame encoder
    box(ax, 2.55, 1.45, 2.05, 1.55, ENC, ENC_EDGE, lw=1.4)
    ax.text(3.575, 2.5, "ResNeXt-50", ha="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(3.575, 2.12, "32×4d, ImageNet init.,\nfine-tuned", ha="center", va="top", fontsize=9,
            color=MUTED, linespacing=1.3)
    ax.text(3.575, 3.3, "Shared frame encoder", ha="center", fontsize=9.5, color=MUTED)
    arrow(ax, 2.05, 2.22, 2.55, 2.22)
    fan = 5.55  # features leave the encoder on a short stem, then fan out to the heads
    ax.plot([4.6, fan], [2.22, 2.22], color=MUTED, lw=1.1)
    ax.text((4.6 + fan) / 2, 2.34, r"$f_1,\ldots,f_{16}$", ha="center", fontsize=10, color=INK)
    ax.text((4.6 + fan) / 2, 2.0, "2048-d each", ha="center", va="top", fontsize=8.5, color=MUTED)

    # 3. three alternative heads
    ys = [3.35, 1.95, 0.55]
    hx, hw, hh = 6.25, 2.3, 0.95
    for (name, detail, fill, edge), y in zip(HEADS, ys):
        box(ax, hx, y - hh / 2, hw, hh, fill, edge, lw=1.3)
        ax.text(hx + hw / 2, y + 0.13, name, ha="center", fontsize=10.5, weight="bold", color=INK)
        ax.text(hx + hw / 2, y - 0.22, detail, ha="center", fontsize=9.5, color=INK)
        arrow(ax, fan, 2.22, hx, y, color=edge, rad=0.0)
    ax.text(hx + hw / 2, 4.15, "Aggregation head (one per model)", ha="center", fontsize=9.5, color=MUTED)

    # 4. classifier and decision
    cx, cw = 9.25, 1.95
    box(ax, cx, 1.45, cw, 1.55, "#F5F7FA", INK, lw=1.2)
    ax.text(cx + cw / 2, 2.62, "Linear → logit", ha="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(cx + cw / 2, 2.27, "dropout 0.4\n(+ LayerNorm for\nrecurrent heads)", ha="center", va="top",
            fontsize=8.5, color=MUTED, linespacing=1.25)
    for (_, _, _, edge), y in zip(HEADS, ys):
        arrow(ax, hx + hw, y, cx, 2.22, color=edge)
    arrow(ax, cx + cw / 2, 1.45, cx + cw / 2, 1.27, color=INK)
    ax.text(cx + cw / 2, 1.08, r"$p=\sigma(\ell)\geq\tau^{*}$", ha="center", fontsize=10.5, color=INK)
    ax.text(cx + cw / 2, 0.66, "Real  or  Fake", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(cx + cw / 2, 0.3, r"$\tau^{*}$ from FF++ validation", ha="center", fontsize=8.5, color=MUTED)

    fig.tight_layout(pad=0.2)
    out = Path(a.out)
    fig.savefig(out / "methodology.svg")
    fig.savefig(out / "methodology.png", dpi=200)
    plt.close(fig)
    print("wrote", out / "methodology.svg", "and", out / "methodology.png")


if __name__ == "__main__":
    main()
