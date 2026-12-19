#!/usr/bin/env python3
"""
run_all.py -- OS-independent driver (Windows / Linux / macOS). Trains and evaluates every (head, seed) and
aggregates. Skips anything already finished, so you can stop (Ctrl+C) and re-run the same command.

  python run_all.py --crop_root D:/deepsight/crops --heads frame_mean lstm lstm_attn --seeds 0 1 2
Add --dry_run to only print the commands.
"""
import argparse
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest_ready.csv")
ap.add_argument("--crop_root", required=True)
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--heads", nargs="+", default=["frame_mean", "lstm", "lstm_attn"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--backbone", default="resnext50", choices=["resnext50", "resnet18"])
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--num_workers", type=int, default=4)
ap.add_argument("--train_compression", default="c23")
ap.add_argument("--dry_run", action="store_true")
a = ap.parse_args()


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    if not a.dry_run:
        subprocess.run(cmd, check=True)


py = sys.executable
for seed in a.seeds:
    for h in a.heads:
        d = os.path.join(a.runs_dir, f"{h}_s{seed}")
        common = ["--manifest", a.manifest, "--crop_root", a.crop_root]
        if not os.path.exists(os.path.join(d, "threshold.json")):
            run([py, "train.py", *common, "--head", h, "--backbone", a.backbone, "--seed", str(seed),
                 "--epochs", str(a.epochs), "--batch_size", str(a.batch_size), "--num_workers", str(a.num_workers),
                 "--train_compression", a.train_compression, "--out_dir", d, "--resume"])
        if not os.path.exists(os.path.join(d, "eval", "metrics.json")):
            run([py, "evaluate.py", *common, "--run_dir", d, "--batch_size", str(a.batch_size), "--num_workers", str(a.num_workers)])
        if not os.path.exists(os.path.join(d, "eval_shuf", "metrics.json")):
            run([py, "evaluate.py", *common, "--run_dir", d, "--batch_size", str(a.batch_size), "--num_workers", str(a.num_workers),
                 "--shuffle_frames", "--tag", "shuf"])
run([py, "aggregate.py", "--runs_dir", a.runs_dir])
run([py, "aggregate.py", "--runs_dir", a.runs_dir, "--tag", "shuf"])
