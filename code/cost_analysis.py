#!/usr/bin/env python3
"""
cost_analysis.py -- parameters, multiply-accumulate operations and measured inference time per 16-frame clip.

  python cost_analysis.py --out paper_artifacts_rev/compute_cost.csv [--latency]

MACs are counted with torch.utils.flop_counter (FLOPs / 2) for one clip of 16 x 3 x 160 x 160.
Latency (optional, GPU) is the median of 200 timed forward passes after 30 warm-up passes, batch size 2 clips,
bfloat16 autocast as in evaluate.py, reported per clip. Run it on an otherwise idle GPU.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from common import HEADS, VideoDetector


def macs(model, x):
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_artifacts_rev/compute_cost.csv")
    ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()
    rows = []
    x = torch.randn(1, 16, 3, 160, 160)
    for h in HEADS:
        m = VideoDetector(h, pretrained=False).eval()
        total = sum(p.numel() for p in m.parameters())
        head = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("backbone."))
        mac_all = macs(m, x)
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            m.backbone(x.flatten(0, 1))  # encoder alone; the head's share is the difference
        mac_bb = fc.get_total_flops() / 2
        if hasattr(m, "lstm"):
            # FlopCounterMode does not count the fused LSTM kernel; add 4 gates x H x (I + H) MACs per step
            lstm_macs = 16 * 4 * m.lstm.hidden_size * (m.lstm.input_size + m.lstm.hidden_size)
            mac_all += lstm_macs
        rec = dict(head=h, params_total_M=total / 1e6, params_head_M=head / 1e6, gmacs_clip=mac_all / 1e9,
                   head_mmacs_clip=(mac_all - mac_bb) / 1e6)
        if a.latency and torch.cuda.is_available():
            dev = torch.device("cuda")
            mm = m.to(dev)
            xb = torch.randn(2, 16, 3, 160, 160, device=dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(30):
                    mm(xb)
                torch.cuda.synchronize()
                ts = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    mm(xb)
                    torch.cuda.synchronize()
                    ts.append(time.perf_counter() - t0)
            rec["ms_per_clip_gpu"] = float(np.median(ts)) * 1000 / 2
            rec["peak_mem_MB_eval_batch2"] = torch.cuda.max_memory_allocated() / 2 ** 20
            torch.cuda.reset_peak_memory_stats()
            m.to("cpu")
        rows.append(rec)
        print(rec)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
