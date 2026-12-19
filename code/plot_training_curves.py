#!/usr/bin/env python3
"""
plot_training_curves.py -- single-column (3.5 in) version of the training-curve figure for the
camera-ready paper (ICACS'27, submission 4041). Same data and panels as the figure written by
revision_analysis.py: training loss, FF++ validation loss and FF++ validation AUROC per epoch for
seeds 0-4 of the three main heads. Reads only the stored history.csv files.

Usage (from code/):
  python plot_training_curves.py --final ../results/runs_final --rev ../results/runs_rev \
         --out ../figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

MAIN = ["frame_mean", "lstm", "lstm_attn"]
LABEL = {"frame_mean": "Frame mean", "lstm": "LSTM", "lstm_attn": "LSTM + attention"}
COLORS = {"frame_mean": "#146C94", "lstm": "#D05B35", "lstm_attn": "#65823C"}
PANELS = (("train_loss", "Training loss"), ("val_loss", "FF++ val. loss"), ("val_auc", "FF++ val. AUROC"))


def history(final, rev, head, seed):
    d = Path(final) / f"{head}_s{seed}" if seed < 3 else Path(rev) / "seeds" / f"{head}_s{seed}"
    return pd.read_csv(d / "history.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="../results/runs_final")
    ap.add_argument("--rev", default="../results/runs_rev")
    ap.add_argument("--out", default="../figures")
    ap.add_argument("--height", type=float, default=1.55, help="figure height in inches (width is 3.5)")
    a = ap.parse_args()

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(3.5, a.height))
    for h in MAIN:
        for s in range(5):
            hh = history(a.final, a.rev, h, s)
            for ax, (col, _) in zip(axes, PANELS):
                ax.plot(hh.epoch, hh[col], color=COLORS[h], alpha=0.55, lw=0.7,
                        label=LABEL[h] if s == 0 else None)
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, fontsize=7, pad=2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
        ax.set_xlabel("Epoch", labelpad=1)
        ax.tick_params(length=2, pad=1.5)
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               fontsize=7, handlelength=1.4, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.88))
    out = Path(a.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"training_curves.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out / "training_curves.pdf")


if __name__ == "__main__":
    main()
