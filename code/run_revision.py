#!/usr/bin/env python3
"""
run_revision.py -- additional experiments requested in the ICACS'27 reviews (submission 4041).

Every model is trained on FF++ c23 training data, selected on FF++ c23 validation data only, and then evaluated on
the FF++ c23 test split and the 518-video Celeb-DF (v2) test list, normally and with shuffled test frames.
The test sets are never used for any choice. Finished steps are skipped, so the script can be re-run after a stop.

  A  diagnostic heads      frame_mean_ln, lstm_mean, attn_frames            seeds 0,1,2
  B  extra seeds           frame_mean, lstm, lstm_attn                      seeds 3,4
  C  learning-rate sweep   frame_mean, lstm, lstm_attn, seed 0, 5 new (encoder lr, head lr) pairs
                           (+ the original pair from runs_final); the pair with the highest best FF++ validation
                           AUROC is retrained with seeds 1 and 2 and evaluated on the test sets
  D  contiguous clips      16 consecutive frames centred on the middle frame, three main heads, seeds 0,1,2
  E  all training fakes    700 real / 2,800 fake, class-weighted loss (w+ = 0.25), three main heads, seed 0
  F  longer training       24 epochs, patience 8, three main heads, seed 0
  G  second encoder        ImageNet ResNet-18 (torchvision IMAGENET1K_V1), three main heads, seeds 0,1,2

  python run_revision.py --phases A B C D E F
"""
import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd

PY = sys.executable
MAIN = ["frame_mean", "lstm", "lstm_attn"]
BASE_LR = (2e-5, 2e-4)
SWEEP = [(1e-5, 2e-4), (5e-5, 2e-4), (1e-5, 1e-3), (2e-5, 1e-3), (5e-5, 1e-3)]
OFFICIAL = "manifest_official_ready.csv"
CONTIG = "manifest_contig_ready.csv"
ALLFAKES = "manifest_allfakes_ready.csv"
ROOT = "runs_rev"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(ROOT, "run_revision.log"), "a") as f:
        f.write(line + "\n")


def sh(cmd):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def lr_tag(lb, lh):
    return f"lrb{lb:.0e}_lrh{lh:.0e}".replace("e-0", "e-")


def job(out, head, seed, manifest=OFFICIAL, crop_root="crops", eval_manifest=None, lr=BASE_LR, epochs=12,
        patience=4, evaluate=True, backbone="resnext50"):
    os.makedirs(out, exist_ok=True)
    common = ["--crop_root", crop_root, "--batch_size", "2", "--num_workers", "0"]
    if not os.path.exists(os.path.join(out, "threshold.json")):
        sh([PY, "train.py", "--manifest", manifest, *common, "--head", head, "--seed", str(seed),
            "--epochs", str(epochs), "--patience", str(patience), "--lr_backbone", str(lr[0]),
            "--lr_head", str(lr[1]), "--backbone", backbone, "--train_compression", "c23", "--out_dir", out, "--resume"])
    if not evaluate:
        return
    em = eval_manifest or manifest
    if not os.path.exists(os.path.join(out, "eval", "metrics.json")):
        sh([PY, "evaluate.py", "--manifest", em, *common, "--run_dir", out])
    if not os.path.exists(os.path.join(out, "eval_shuf", "metrics.json")):
        sh([PY, "evaluate.py", "--manifest", em, *common, "--run_dir", out, "--shuffle_frames", "--tag", "shuf"])


def best_val(run_dir):
    return json.load(open(os.path.join(run_dir, "threshold.json")))["val_auc"]


def phase_c():
    choice = {}
    for h in MAIN:
        cands = {BASE_LR: os.path.join("runs_final", f"{h}_s0")}
        for lr in SWEEP:
            d = os.path.join(ROOT, "lr_sweep", f"{h}_{lr_tag(*lr)}_s0")
            job(d, h, 0, lr=lr, evaluate=False)
            cands[lr] = d
        vals = {lr: best_val(d) for lr, d in cands.items()}
        win = max(vals, key=vals.get)  # selection uses FF++ validation AUROC only
        choice[h] = dict(lr_backbone=win[0], lr_head=win[1], val_auc=vals[win],
                         all=[dict(lr_backbone=k[0], lr_head=k[1], val_auc=v) for k, v in vals.items()])
        log(f"[sweep] {h}: selected {win} (val AUROC {vals[win]:.4f})")
        if win == BASE_LR:
            continue  # tuned model = original runs_final models
        for s in (0, 1, 2):
            d = cands[win] if s == 0 else os.path.join(ROOT, "lr_sweep", f"{h}_{lr_tag(*win)}_s{s}")
            job(d, h, s, lr=win)
    json.dump(choice, open(os.path.join(ROOT, "lr_sweep", "selection.json"), "w"), indent=1)


def build_allfakes():
    if os.path.exists(ALLFAKES):
        return True
    if not os.path.exists("manifest_extra_trainfakes_ready.csv"):
        return False
    a, b = pd.read_csv(OFFICIAL), pd.read_csv("manifest_extra_trainfakes_ready.csv")
    b = b[a.columns]
    assert b.ok.astype(str).str.lower().eq("true").all(), "some extra fakes failed preprocessing"
    m = pd.concat([a, b], ignore_index=True)
    assert m.video_id.is_unique
    m.to_csv(ALLFAKES, index=False)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", nargs="+", default=list("ABCDEF"))
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    pending = list(a.phases)
    while pending:
        progressed = False
        for ph in list(pending):
            if ph == "A":
                for s in (0, 1, 2):
                    for h in ("frame_mean_ln", "lstm_mean", "attn_frames"):
                        job(os.path.join(ROOT, "heads", f"{h}_s{s}"), h, s)
            elif ph == "B":
                for s in (3, 4):
                    for h in MAIN:
                        job(os.path.join(ROOT, "seeds", f"{h}_s{s}"), h, s)
            elif ph == "C":
                phase_c()
            elif ph == "D":
                if not os.path.exists(CONTIG):
                    continue
                for s in (0, 1, 2):
                    for h in MAIN:
                        job(os.path.join(ROOT, "contig", f"{h}_s{s}"), h, s, manifest=CONTIG, crop_root="crops_contig")
            elif ph == "E":
                if not build_allfakes():
                    continue
                for h in MAIN:
                    job(os.path.join(ROOT, "allfakes", f"{h}_s0"), h, 0, manifest=ALLFAKES, eval_manifest=OFFICIAL)
            elif ph == "F":
                for h in MAIN:
                    job(os.path.join(ROOT, "long", f"{h}_s0"), h, 0, epochs=24, patience=8)
            elif ph == "G":
                for s in (0, 1, 2):
                    for h in MAIN:
                        job(os.path.join(ROOT, "resnet18", f"{h}_s{s}"), h, s, backbone="resnet18")
            pending.remove(ph)
            progressed = True
            log(f"phase {ph} done")
        if pending and not progressed:
            log(f"waiting for preprocessing: {pending}")
            time.sleep(300)
    log("all requested phases finished")


if __name__ == "__main__":
    main()
