#!/usr/bin/env python3
"""
train.py -- train ONE model variant on DFDC-train, select on DFDC-val, never touch test data.

  python train.py --manifest manifest_ready.csv --crop_root /content/crops --head lstm_attn --seed 0 --out_dir runs/lstm_attn_s0

Outputs in out_dir: best.pt, last.pt (resume), history.csv, config.json, threshold.json, val_scores.csv
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import HEADS, ClipDataset, VideoDetector, load_ready, normalize, predict, seed_everything, seed_worker
from metrics_utils import compute_metrics, pick_threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest_ready.csv")
    ap.add_argument("--crop_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--head", choices=HEADS, default="lstm_attn")
    ap.add_argument("--backbone", choices=["resnext50", "resnet18"], default="resnext50")
    ap.add_argument("--train_dataset", default="ffpp")
    ap.add_argument("--train_compression", default="c23")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr_backbone", type=float, default=2e-5)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_train", type=int, default=0, help="smoke test: use only N training videos")
    a = ap.parse_args()

    seed_everything(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and dev.type == "cuda"
    df = load_ready(a.manifest)
    base = df[(df.dataset == a.train_dataset) & (df.compression == a.train_compression)]
    tr, va = base[base.split == "train"], base[base.split == "val"]
    assert len(tr) and len(va), "empty train/val: check --train_dataset/--train_compression against manifest_ready.csv"
    if a.max_train:
        tr, va = tr.sample(min(a.max_train, len(tr)), random_state=0), va.head(max(8, a.max_train // 4))
    print(f"train {len(tr)} (fake {int(tr.label.sum())})  val {len(va)} (fake {int(va.label.sum())})  device {dev}")
    g = torch.Generator()
    g.manual_seed(a.seed)
    mk = lambda d, train, shuf: DataLoader(ClipDataset(d, a.crop_root, train=train), batch_size=a.batch_size,
                                          shuffle=shuf, drop_last=train, num_workers=a.num_workers, pin_memory=True,
                                          worker_init_fn=seed_worker, generator=g,
                                          persistent_workers=a.num_workers > 0)
    dl_tr, dl_va = mk(tr, True, True), mk(va, False, False)

    model = VideoDetector(a.head, backbone=a.backbone).to(dev)
    bb = list(model.backbone.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([dict(params=bb, lr=a.lr_backbone), dict(params=other, lr=a.lr_head)],
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pos_w = torch.tensor((len(tr) - tr.label.sum()) / max(1, tr.label.sum()), dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    hist, best_auc, bad, start = [], -1.0, 0, 0
    last = os.path.join(a.out_dir, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best_auc, bad, start = ck["hist"], ck["best_auc"], ck["bad"], ck["epoch"] + 1
        print("resumed from epoch", start)

    cfg = dict(vars(a), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
               params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 2), n_train=len(tr), n_val=len(va))
    json.dump(cfg, open(os.path.join(a.out_dir, "config.json"), "w"), indent=1)
    t_start = time.time()
    for ep in range(start, a.epochs):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y, _ in tqdm(dl_tr, desc=f"epoch {ep+1}/{a.epochs}", leave=False):
            x, y = normalize(x.to(dev, non_blocking=True)), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                loss = crit(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            n += len(y)
        sched.step()
        ids, p = predict(model, dl_va, dev, amp)
        yv = va.reset_index(drop=True).label.values[ids]
        vm = compute_metrics(yv, p, 0.5, n_boot=0)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(yv).float()))
        rec = dict(epoch=ep + 1, train_loss=tl / max(1, n), val_loss=vloss, val_auc=vm["auc"], val_acc=vm.get("acc"),
                   seconds=round(time.time() - t0, 1))
        hist.append(rec)
        pd.DataFrame(hist).to_csv(os.path.join(a.out_dir, "history.csv"), index=False)
        print(rec)
        if vm["auc"] > best_auc:
            best_auc, bad = vm["auc"], 0
            torch.save(model.state_dict(), os.path.join(a.out_dir, "best.pt"))
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist,
                        best_auc=best_auc, bad=bad, epoch=ep), last)
        if bad >= a.patience:
            print("early stop"); break

    model.load_state_dict(torch.load(os.path.join(a.out_dir, "best.pt"), map_location=dev))
    ids, p = predict(model, dl_va, dev, amp)
    vv = va.reset_index(drop=True).iloc[ids]
    thr = pick_threshold(vv.label.values, p)
    json.dump(dict(threshold=thr, val_auc=float(best_auc), selected_on=f"{a.train_dataset}_{a.train_compression}_val"),
              open(os.path.join(a.out_dir, "threshold.json"), "w"), indent=1)
    vv.assign(p_fake=p)[["video_id", "label", "group", "p_fake"]].to_csv(os.path.join(a.out_dir, "val_scores.csv"), index=False)
    cfg["train_minutes"] = round((time.time() - t_start) / 60, 1)
    json.dump(cfg, open(os.path.join(a.out_dir, "config.json"), "w"), indent=1)
    print(f"done. best val AUC {best_auc:.4f}, val-chosen threshold {thr:.3f}, {cfg['train_minutes']} min")


if __name__ == "__main__":
    main()
