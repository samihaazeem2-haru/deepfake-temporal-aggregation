#!/usr/bin/env python3
"""
evaluate.py -- evaluate a trained run on the in-domain test split (all compressions) and the unseen Celeb-DF.

  python evaluate.py --manifest manifest_ready.csv --crop_root /content/crops --run_dir runs/lstm_attn_s0
  python evaluate.py ... --shuffle_frames --tag shuf        # temporal ablation at test time

Threshold-free AUC is the primary metric. Accuracy/F1 use the threshold chosen on the training-domain VAL split (threshold.json),
never tuned on the test sets. Bootstrap CIs resample GROUPS (source/identity), not single videos.
Outputs: <run_dir>/eval[_tag]/metrics.json, scores.csv, roc.png
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import ClipDataset, VideoDetector, load_ready, predict, seed_everything
from metrics_utils import compute_metrics


def build_subsets(df):
    s = {}
    for ds in ("ffpp", "dfdc"):
        t = df[(df.dataset == ds) & (df.split == "test")]
        for c in sorted(t.compression.unique()):
            tc = t[t.compression == c]
            s[f"{ds}_test_{c}_all"] = tc
            if ds == "ffpp":
                reals = tc[tc.label == 0]
                for m in sorted(set(tc.method) - {"real"}):
                    s[f"{ds}_test_{c}_{m}"] = pd.concat([reals, tc[tc.method == m]])
    cd = df[df.dataset == "celebdf"]
    if len(cd):
        s["celebdf_all"] = cd
        off = cd.official_test.astype(str).str.lower().eq("true")
        if off.any():
            s["celebdf_official_test"] = cd[off]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest_ready.csv")
    ap.add_argument("--crop_root", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--shuffle_frames", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()

    seed_everything(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(os.path.join(a.run_dir, "config.json")))
    thr = json.load(open(os.path.join(a.run_dir, "threshold.json")))["threshold"]
    model = VideoDetector(cfg["head"], pretrained=False, backbone=cfg.get("backbone", "resnext50")).to(dev)
    model.load_state_dict(torch.load(os.path.join(a.run_dir, "best.pt"), map_location=dev))

    df = load_ready(a.manifest)
    subsets = build_subsets(df)
    need = pd.concat(subsets.values()).drop_duplicates("video_id").reset_index(drop=True)
    dl = DataLoader(ClipDataset(need, a.crop_root, shuffle_frames=a.shuffle_frames), batch_size=a.batch_size,
                    shuffle=False, num_workers=a.num_workers, pin_memory=True)
    ids, p = predict(model, dl, dev)
    need = need.iloc[ids].assign(p_fake=p)
    out = os.path.join(a.run_dir, "eval" + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(out, exist_ok=True)
    need[["video_id", "dataset", "method", "compression", "label", "group", "p_fake"]].to_csv(
        os.path.join(out, "scores.csv"), index=False)
    score = need.set_index("video_id").p_fake
    res = {"_meta": dict(head=cfg["head"], seed=cfg["seed"], threshold_from_val=thr,
                         shuffle_frames=a.shuffle_frames)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    plt.figure(figsize=(5, 5))
    for name, sub in subsets.items():
        pp = score.loc[sub.video_id].values
        res[name] = compute_metrics(sub.label.values, pp, thr, groups=sub.group.values, n_boot=a.n_boot)
        r = res[name]
        print(f"{name:28s} n={r['n']:5d}  AUC={r['auc']:.4f} {r.get('auc_ci95')}  balAcc@valthr={r.get('balanced_acc', float('nan')):.3f}")
        if name in ("dfdc_test", "celebdf_all") or name.endswith("_all"):
            fpr, tpr, _ = roc_curve(sub.label.values, pp)
            plt.plot(fpr, tpr, label=f"{name} (AUC {r['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k:")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate (fake = positive)")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(os.path.join(out, "roc.png"), dpi=200)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
