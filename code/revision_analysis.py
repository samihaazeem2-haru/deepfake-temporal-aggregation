#!/usr/bin/env python3
"""
revision_analysis.py -- tables, tests and figures added for the camera-ready revision (ICACS'27, submission 4041).
Reads only stored score files; no model is run.

Outputs in --out (default paper_artifacts_rev/):
  primary_5seed.csv        mean / sample SD over seeds 0-4 of AUROC, balanced accuracy, F1 (main heads)
  per_seed.csv             every (head, seed, test set) AUROC with its group-bootstrap interval
  paired_tests.csv         per-seed DeLong tests and group-bootstrap intervals of AUROC differences
  across_seed_tests.csv    paired t-tests over seed-matched AUROC differences
  per_method_shuffle.csv   FF++ per-method AUROC, ordered and shuffled
  extra_experiments.csv    diagnostic heads, tuned learning rates, contiguous clips, all fakes, longer training
  lr_sweep.csv             best FF++ validation AUROC for every learning-rate pair (seed 0)
  training_curves.(png|pdf)
  auc_by_seed.(png|pdf)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

MAIN = ["frame_mean", "lstm", "lstm_attn"]
LABEL = {"frame_mean": "Frame mean", "lstm": "LSTM", "lstm_attn": "LSTM + attention",
         "frame_mean_ln": "Frame mean + LN", "lstm_mean": "LSTM, mean of outputs",
         "attn_frames": "Attention over frames"}
SETS = {"ffpp_test_c23_all": "FF++", "celebdf_all": "Celeb-DF"}
METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


# ----------------------------------------------------------------------------- DeLong (fast, Sun & Xu 2014)
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_paired(y, p1, p2):
    """Two-sided DeLong test for two correlated AUROCs on the same videos. Returns auc1, auc2, z, p."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    v10, v01, aucs = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        auc = tz[:m].sum() / m / n - (m + 1.0) / 2.0 / n
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
        aucs.append(auc)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    s = s10 / m + s01 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


def group_boot_diff(y, p1, p2, groups, n_boot=1000, seed=0):
    """Percentile 95% interval of AUROC(p1) - AUROC(p2), resampling whole manifest groups."""
    y, p1, p2, g = map(np.asarray, (y, p1, p2, groups))
    sets = [np.where(g == u)[0] for u in np.unique(g)]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([sets[k] for k in rng.integers(0, len(sets), len(sets))])
        if len(np.unique(y[idx])) < 2:
            continue
        d.append(roc_auc_score(y[idx], p1[idx]) - roc_auc_score(y[idx], p2[idx]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ----------------------------------------------------------------------------- loading
def subset(scores, name):
    if name == "celebdf_all":
        return scores[scores.dataset == "celebdf"]
    f = scores[scores.dataset == "ffpp"]
    m = name[len("ffpp_test_c23_"):]
    return f if m == "all" else f[(f.label == 0) | (f.method == m)]


def load_run(d):
    d = Path(d)
    if not (d / "eval" / "metrics.json").exists():
        return None
    r = dict(dir=d, cfg=json.loads((d / "config.json").read_text()), hist=pd.read_csv(d / "history.csv"),
             metrics=json.loads((d / "eval" / "metrics.json").read_text()),
             scores=pd.read_csv(d / "eval" / "scores.csv"))
    if (d / "eval_shuf" / "metrics.json").exists():
        r["metrics_shuf"] = json.loads((d / "eval_shuf" / "metrics.json").read_text())
        r["scores_shuf"] = pd.read_csv(d / "eval_shuf" / "scores.csv")
    r["scores"]["p_fake"] = r["scores"].p_fake.astype(np.float32)
    return r


def main_runs(final, rev):
    runs = {}
    for h in MAIN:
        for s in range(5):
            d = Path(final) / f"{h}_s{s}" if s < 3 else Path(rev) / "seeds" / f"{h}_s{s}"
            r = load_run(d)
            if r is not None:
                runs[(h, s)] = r
    return runs


def msd(v):
    v = np.asarray(v, float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan"), len(v))


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}" if np.isfinite(s) else f"{m:.3f}"


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="runs_final")
    ap.add_argument("--rev", default="runs_rev")
    ap.add_argument("--out", default="paper_artifacts_rev")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    runs = main_runs(a.final, a.rev)
    seeds = sorted({s for _, s in runs})
    print("main runs found:", sorted(runs))

    # per-seed table and summary
    rows = []
    for (h, s), r in sorted(runs.items()):
        for key, name in SETS.items():
            m = r["metrics"][key]
            rows.append(dict(head=h, seed=s, test=name, auc=m["auc"], ci_low=m["auc_ci95"][0], ci_high=m["auc_ci95"][1],
                             balanced_acc=m["balanced_acc"], f1=m["f1"], ap=m["ap"],
                             shuffled_auc=r["metrics_shuf"][key]["auc"] if "metrics_shuf" in r else np.nan,
                             selected_epoch=int(r["hist"].val_auc.idxmax()) + 1,
                             best_val_auc=float(r["hist"].val_auc.max())))
    per_seed = pd.DataFrame(rows)
    per_seed["shuffle_delta"] = per_seed.shuffled_auc - per_seed.auc
    per_seed.to_csv(out / "per_seed.csv", index=False)
    summ = []
    for (t, h), g in per_seed.groupby(["test", "head"]):
        rec = dict(test=t, head=h, n_seeds=len(g))
        for k in ("auc", "balanced_acc", "f1"):
            mu, sd, _ = msd(g[k])
            rec[f"{k}_mean"], rec[f"{k}_sd"] = mu, sd
        rec["mean_best_in_every_seed"] = None
        summ.append(rec)
    summ = pd.DataFrame(summ)
    # does frame_mean have the highest AUROC in every seed?
    for t in SETS.values():
        p = per_seed[per_seed.test == t].pivot(index="seed", columns="head", values="auc")
        wins = (p.idxmax(axis=1) == "frame_mean")
        summ.loc[summ.test == t, "mean_best_in_every_seed"] = f"{int(wins.sum())}/{len(wins)}"
    summ.to_csv(out / "primary_5seed.csv", index=False)
    print(summ.to_string(index=False))

    # paired tests
    pt = []
    for s in seeds:
        for other in ("lstm_attn", "lstm"):
            if ("frame_mean", s) not in runs or (other, s) not in runs:
                continue
            for key, name in SETS.items():
                A = subset(runs[("frame_mean", s)]["scores"], key).set_index("video_id")
                B = subset(runs[(other, s)]["scores"], key).set_index("video_id").loc[A.index]
                a1, a2, z, p = delong_paired(A.label.values, A.p_fake.values, B.p_fake.values)
                lo, hi = group_boot_diff(A.label.values, A.p_fake.values, B.p_fake.values, A.group.values)
                pt.append(dict(seed=s, comparison=f"frame_mean - {other}", test=name, auc_frame_mean=a1,
                               auc_other=a2, diff=a1 - a2, delong_z=z, delong_p=p, boot_low=lo, boot_high=hi))
    pt = pd.DataFrame(pt)
    pt.to_csv(out / "paired_tests.csv", index=False)
    across = []
    for comp, g in pt.groupby(["comparison", "test"]):
        tt = stats.ttest_1samp(g["diff"], 0.0)
        across.append(dict(comparison=comp[0], test=comp[1], n_seeds=len(g), mean_diff=g["diff"].mean(),
                           sd_diff=g["diff"].std(ddof=1), t=tt.statistic, p=tt.pvalue,
                           n_seeds_positive=int((g["diff"] > 0).sum())))
    pd.DataFrame(across).to_csv(out / "across_seed_tests.csv", index=False)
    print(pd.DataFrame(across).to_string(index=False))
    print(pt.groupby(["comparison", "test"]).agg(p_max=("delong_p", "max"), p_min=("delong_p", "min"),
                                                 lo_min=("boot_low", "min")).to_string())

    # per-method ordered vs shuffled
    pm = []
    for (h, s), r in runs.items():
        if "metrics_shuf" not in r:
            continue
        for m in METHODS:
            k = f"ffpp_test_c23_{m}"
            pm.append(dict(head=h, seed=s, method=m, auc=r["metrics"][k]["auc"], auc_shuf=r["metrics_shuf"][k]["auc"]))
    pm = pd.DataFrame(pm)
    pm["delta"] = pm.auc_shuf - pm.auc
    pm.to_csv(out / "per_method_seed.csv", index=False)
    pms = pm.groupby(["method", "head"]).agg(auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
                                             shuf_mean=("auc_shuf", "mean"), shuf_sd=("auc_shuf", "std"),
                                             delta_mean=("delta", "mean"), n_neg=("delta", lambda d: int((d < 0).sum())),
                                             n=("delta", "size")).reset_index()
    pms.to_csv(out / "per_method_shuffle.csv", index=False)

    # additional experiments
    rev = Path(a.rev)
    groups = {}
    for h in ("frame_mean_ln", "lstm_mean", "attn_frames"):
        groups[("Diagnostic heads", h)] = [rev / "heads" / f"{h}_s{s}" for s in range(3)]
    sel_path = rev / "lr_sweep" / "selection.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        sweep = []
        for h, v in sel.items():
            for c in v["all"]:
                sweep.append(dict(head=h, lr_backbone=c["lr_backbone"], lr_head=c["lr_head"], val_auc=c["val_auc"],
                                  selected=(c["lr_backbone"], c["lr_head"]) == (v["lr_backbone"], v["lr_head"])))
            tag = f"lrb{v['lr_backbone']:.0e}_lrh{v['lr_head']:.0e}".replace("e-0", "e-")
            base = (v["lr_backbone"], v["lr_head"]) == (2e-5, 2e-4)
            groups[("Tuned learning rates", h)] = [Path(a.final) / f"{h}_s{s}" if base else
                                                   rev / "lr_sweep" / f"{h}_{tag}_s{s}" for s in range(3)]
        pd.DataFrame(sweep).to_csv(out / "lr_sweep.csv", index=False)
    for h in MAIN:
        groups[("Contiguous 16-frame clips", h)] = [rev / "contig" / f"{h}_s{s}" for s in range(3)]
        groups[("All training fakes, weighted loss", h)] = [rev / "allfakes" / f"{h}_s0"]
        groups[("24 epochs, patience 8", h)] = [rev / "long" / f"{h}_s0"]
        groups[("ResNet-18 encoder", h)] = [rev / "resnet18" / f"{h}_s{s}" for s in range(3)]
        groups[("Reference: original protocol", h)] = [Path(a.final) / f"{h}_s{s}" for s in range(3)]
    ex = []
    for (cond, h), dirs in groups.items():
        rs = [r for r in (load_run(d) for d in dirs) if r is not None]
        if not rs:
            continue
        rec = dict(condition=cond, head=h, n_seeds=len(rs),
                   best_val_auc_mean=float(np.mean([r["hist"].val_auc.max() for r in rs])),
                   selected_epochs=",".join(str(int(r["hist"].val_auc.idxmax()) + 1) for r in rs),
                   lr=f"{rs[0]['cfg']['lr_backbone']:g}/{rs[0]['cfg']['lr_head']:g}",
                   params_M=rs[0]["cfg"]["params_M"])
        for key, name in SETS.items():
            mu, sd, _ = msd([r["metrics"][key]["auc"] for r in rs])
            rec[f"{name}_auc_mean"], rec[f"{name}_auc_sd"] = mu, sd
            rec[f"{name}_auc_seeds"] = ",".join(f"{r['metrics'][key]['auc']:.3f}" for r in rs)
            if all("metrics_shuf" in r for r in rs):
                d = [r["metrics_shuf"][key]["auc"] - r["metrics"][key]["auc"] for r in rs]
                rec[f"{name}_shuffle_delta"] = ",".join(f"{x:+.3f}" for x in d)
        ex.append(rec)
    ex = pd.DataFrame(ex)
    ex.to_csv(out / "extra_experiments.csv", index=False)
    if len(ex):
        print(ex[["condition", "head", "n_seeds", "best_val_auc_mean", "FF++_auc_mean", "FF++_auc_sd",
                  "Celeb-DF_auc_mean", "Celeb-DF_auc_sd"]].to_string(index=False))

    # figures (IEEE single column: 3.5 in wide)
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
    colors = {"frame_mean": "#146C94", "lstm": "#D05B35", "lstm_attn": "#65823C"}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1))
    for h in MAIN:
        hs = [runs[(h, s)]["hist"] for s in seeds if (h, s) in runs]
        for i, (col, title) in enumerate((("train_loss", "Training loss"), ("val_loss", "FF++ validation loss"),
                                          ("val_auc", "FF++ validation AUROC"))):
            for j, hh in enumerate(hs):
                axes[i].plot(hh.epoch, hh[col], color=colors[h], alpha=0.55, lw=0.9,
                             label=LABEL[h] if j == 0 else None)
            axes[i].set_title(title, fontsize=8)
            axes[i].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            axes[i].set_xlabel("Epoch")
            axes[i].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"training_curves.{ext}", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for j, h in enumerate(MAIN):
        xs = np.arange(2) + (j - 1) * 0.22
        vals = [per_seed[(per_seed["head"] == h) & (per_seed.test == t)].sort_values("seed").auc.values
                for t in SETS.values()]
        for x, v in zip(xs, vals):
            ax.scatter(np.full(len(v), x), v, color=colors[h], alpha=0.45, s=10, lw=0)
        ax.errorbar(xs, [v.mean() for v in vals], yerr=[v.std(ddof=1) for v in vals], fmt="o", color=colors[h],
                    capsize=3, markersize=4, lw=1.0, label=LABEL[h])
    ax.set_xticks(range(2), ["FF++ c23 test", "Celeb-DF test list"])
    ax.set_ylabel("Video-level AUROC")
    ax.set_ylim(0.3, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=7)
    fig.tight_layout(pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"auc_by_seed.{ext}", dpi=300)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
