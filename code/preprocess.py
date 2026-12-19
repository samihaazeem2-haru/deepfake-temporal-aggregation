#!/usr/bin/env python3
"""
preprocess.py -- ONE consistent face-crop pipeline for every dataset (train and test alike).

For each video in manifest.csv:
  1. pick T frames uniformly over the WHOLE video (deterministic, no randomness),
  2. detect faces with MTCNN (facenet-pytorch) on a downscaled copy; keep the largest face per frame,
  3. frames without a detection reuse the nearest detected box in the same video (NO whole-frame fallback;
     a video with zero detections is excluded and logged),
  4. square crop with margin, resize to img_size, save uint8 array (T,H,W,3) RGB as .npy.

Writes <manifest>_ready.csv with columns: crop_path, ok, det_frac, total_frames, error.
Resumable: re-running skips videos whose log line already exists. Keep --out_dir and the log on Drive.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def frame_indices(total, T, sampling="uniform"):
    """uniform: T indices spread over the whole video (original protocol).
    contiguous: T consecutive indices centred on the middle frame (revision experiment)."""
    if sampling == "contiguous":
        start = max(0, (total - T) // 2)
        return np.minimum(np.arange(start, start + T), total - 1)
    return np.linspace(0, total - 1, T).round().astype(int)


def sample_frames(path, T, sampling="uniform"):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 300
    want = frame_indices(total, T, sampling)
    need, last, got, i = set(want.tolist()), int(want.max()), {}, 0
    while i <= last:
        if not cap.grab():
            break
        if i in need:
            ok, fr = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if not got:
        raise RuntimeError("no frames decoded")
    keys = np.array(sorted(got))
    frames = [got[int(keys[np.abs(keys - w).argmin()])] for w in want]
    return frames, total


def detect_boxes(mtcnn, frames, max_side=640):
    H, W = frames[0].shape[:2]
    scale = min(1.0, max_side / max(H, W))
    small = [cv2.resize(f, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) for f in frames] \
        if scale < 1 else frames
    boxes, _ = mtcnn.detect(np.stack(small))
    out = []
    for b in boxes:
        if b is None or len(b) == 0:
            out.append(None)
            continue
        b = np.asarray(b).reshape(-1, 4)
        k = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
        out.append(b[k] / scale)
    return out


def crop_square(img, box, margin, size):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(max(x2 - x1, y2 - y1) * (1 + margin), H, W)
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    s = max(2, int(round(side)))
    crop = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_CUBIC)


def process(row, mtcnn, a):
    frames, total = sample_frames(row["path"], a.num_frames, a.sampling)
    boxes = detect_boxes(mtcnn, frames)
    have = [i for i, b in enumerate(boxes) if b is not None]
    if not have:
        raise RuntimeError("no_face_in_any_frame")
    for i in range(len(boxes)):
        if boxes[i] is None:
            boxes[i] = boxes[min(have, key=lambda j: abs(j - i))]
    clip = np.stack([crop_square(f, b, a.margin, a.img_size) for f, b in zip(frames, boxes)]).astype(np.uint8)
    return clip, len(have) / len(boxes), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out_dir", required=True, help="where .npy crops go (use Drive for resumability)")
    ap.add_argument("--log", default=None, help="jsonl log (default: <out_dir>/preprocess_log.jsonl)")
    ap.add_argument("--num_frames", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=160)
    ap.add_argument("--margin", type=float, default=0.30)
    ap.add_argument("--limit_per_dataset", type=int, default=0, help="smoke test: only first N videos per dataset/split/label")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sampling", choices=["uniform", "contiguous"], default="uniform")
    ap.add_argument("--ready_out", default=None, help="output manifest (default: <manifest>_ready.csv)")
    ap.add_argument("--config_out", default=None, help="default: <out_dir>/preprocess_config.json")
    a = ap.parse_args()

    import torch
    from facenet_pytorch import MTCNN
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    mtcnn = MTCNN(keep_all=True, device=dev, post_process=False, min_face_size=40)

    m = pd.read_csv(a.manifest)
    if a.limit_per_dataset:
        m = m.groupby(["dataset", "split", "label"], group_keys=False).head(a.limit_per_dataset).reset_index(drop=True)
    os.makedirs(a.out_dir, exist_ok=True)
    log_path = a.log or os.path.join(a.out_dir, "preprocess_log.jsonl")
    done = {}
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            done[r["video_id"]] = r
    t0 = time.time()
    with open(log_path, "a") as lf:
        for _, row in tqdm(m.iterrows(), total=len(m), desc="preprocess"):
            vid = row["video_id"]
            rel = os.path.join(row["dataset"], vid + ".npy")
            full = os.path.join(a.out_dir, rel)
            if vid in done and (not done[vid]["ok"] or os.path.exists(full)):
                continue
            os.makedirs(os.path.dirname(full), exist_ok=True)
            try:
                clip, frac, total = process(row, mtcnn, a)
                np.save(full, clip)
                rec = dict(video_id=vid, ok=True, crop_path=rel, det_frac=round(frac, 3), total_frames=total, error="")
            except Exception as e:
                rec = dict(video_id=vid, ok=False, crop_path="", det_frac=0.0, total_frames=0, error=str(e)[:200])
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            done[vid] = rec
    ready = m.merge(pd.DataFrame(done.values()), on="video_id", how="left")
    ready["ok"] = ready["ok"].fillna(False).astype(bool)
    out_csv = a.ready_out or (a.manifest.replace(".csv", "") + "_ready.csv")
    ready.to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv}   ({(time.time()-t0)/60:.1f} min this run)")
    print("=== exclusions / face-detection quality (REPORT THESE IN THE PAPER) ===")
    g = ready.groupby(["dataset", "label"])
    print(pd.DataFrame(dict(n=g.size(), failed=g.apply(lambda d: int((~d.ok).sum())),
                            mean_det_frac=g.apply(lambda d: round(d[d.ok].det_frac.mean(), 3)))))
    print("If failures or det_frac differ strongly between real and fake, the preprocessing itself can leak the label.")
    with open(a.config_out or os.path.join(a.out_dir, "preprocess_config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)


if __name__ == "__main__":
    main()
