"""Metrics with fake=1 as the POSITIVE class. numpy/sklearn only (no torch)."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, roc_auc_score,
                             roc_curve)


def pick_threshold(y, p):
    """Threshold maximising balanced accuracy (Youden J). Must be chosen on VALIDATION data only."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    k = int(np.argmax(j))
    t = float(thr[k])
    return t if np.isfinite(t) else 0.5


def _point_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * tpr / max(1e-12, prec + tpr)
    return dict(acc=(tp + tn) / max(1, len(y)), balanced_acc=(tpr + tnr) / 2, precision=prec,
                recall=tpr, specificity=tnr, f1=f1, TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


def compute_metrics(y, p, thr=0.5, groups=None, n_boot=1000, seed=0):
    """y: 1=fake, 0=real. p: P(fake). groups: optional array; bootstrap resamples whole groups
    (videos from the same source/identity are not independent)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = dict(n=int(len(y)), n_fake=int(y.sum()), n_real=int((1 - y).sum()), threshold=float(thr))
    if len(np.unique(y)) < 2:
        out["auc"] = float("nan")
        return out
    out["auc"] = float(roc_auc_score(y, p))
    out["ap"] = float(average_precision_score(y, p))
    out.update({k: (float(v) if isinstance(v, float) else v) for k, v in _point_metrics(y, p, thr).items()})
    if n_boot <= 0:
        return out
    rng = np.random.default_rng(seed)
    if groups is None:
        index_sets = [np.array([i]) for i in range(len(y))]
    else:
        g = np.asarray(groups)
        index_sets = [np.where(g == u)[0] for u in np.unique(g)]
    aucs, bals = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(index_sets), len(index_sets))
        idx = np.concatenate([index_sets[k] for k in pick])
        yt, pp = y[idx], p[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, pp))
        bals.append(_point_metrics(yt, pp, thr)["balanced_acc"])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else [float("nan")] * 2
    out["auc_ci95"] = ci(aucs)
    out["balanced_acc_ci95"] = ci(bals)
    out["bootstrap"] = "group" if groups is not None else "video"
    return out
