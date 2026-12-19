"""Audit saved predictions and produce manuscript tables/figure without rerunning models."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


def rows_for_subset(scores, name):
    if name == "celebdf_all" or name == "celebdf_official_test":
        return scores[scores.dataset == "celebdf"]
    prefix = "ffpp_test_c23_"
    if name.startswith(prefix):
        method = name[len(prefix):]
        frame = scores[scores.dataset == "ffpp"]
        return frame if method == "all" else frame[(frame.label == 0) | (frame.method == method)]
    raise ValueError(f"Unexpected subset: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs_final")
    parser.add_argument("--out-dir", default="paper_artifacts")
    parser.add_argument("--manifest", default="manifest_official_ready.csv")
    args = parser.parse_args()
    root = Path(args.runs_dir)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    eligible = manifest[manifest["ok"].astype(str).str.lower().eq("true")]
    expected = eligible[((eligible.dataset == "ffpp") & (eligible.split == "test")) |
                        (eligible.dataset == "celebdf")]
    expected_ids = set(expected.video_id)
    expected_val = eligible[(eligible.dataset == "ffpp") & (eligible.split == "val") &
                            (eligible.compression == "c23")]

    records = []
    training = []
    for run in sorted(root.glob("*_s?")):
        cfg = json.loads((run / "config.json").read_text())
        history = pd.read_csv(run / "history.csv")
        best = history.loc[history.val_auc.idxmax()]
        selected = json.loads((run / "threshold.json").read_text())
        assert selected["selected_on"] == "ffpp_c23_val", (run, "threshold source")
        assert abs(selected["val_auc"] - best.val_auc) < 1e-9, (run, "checkpoint AUC")
        val_scores = pd.read_csv(run / "val_scores.csv")
        val_scores["p_fake"] = val_scores.p_fake.astype(np.float32)
        assert set(val_scores.video_id) == set(expected_val.video_id), (run, "validation IDs")
        assert (val_scores.set_index("video_id").label ==
                expected_val.set_index("video_id").label.loc[val_scores.video_id].values).all(), \
            (run, "validation labels")
        assert abs(roc_auc_score(val_scores.label, val_scores.p_fake) - best.val_auc) < 1e-9, \
            (run, "validation AUC")
        fpr, tpr, thresholds = roc_curve(val_scores.label, val_scores.p_fake)
        chosen = float(thresholds[np.argmax(tpr - fpr)])
        assert abs(chosen - selected["threshold"]) < 1e-9, (run, "validation threshold")
        training.append(dict(head=cfg["head"], seed=cfg["seed"], epochs_completed=len(history),
                             selected_epoch=int(best.epoch), best_val_auc=float(best.val_auc),
                             train_minutes=cfg["train_minutes"], parameters_million=cfg["params_M"]))
        for tag, folder in (("normal", "eval"), ("shuffled", "eval_shuf")):
            metrics = json.loads((run / folder / "metrics.json").read_text())
            assert abs(metrics["_meta"]["threshold_from_val"] - selected["threshold"]) < 1e-9, \
                (run, folder, "test threshold")
            scores = pd.read_csv(run / folder / "scores.csv")
            # Predictions were produced as float32. Restore that dtype before
            # comparing with a saved threshold at an exact score tie.
            scores["p_fake"] = scores.p_fake.astype(np.float32)
            assert scores.video_id.is_unique, (run, folder, "duplicate scores")
            assert set(scores.video_id) == expected_ids, (run, folder, "manifest mismatch")
            labels = expected.set_index("video_id").label
            assert (scores.set_index("video_id").label == labels.loc[scores.video_id].values).all(), \
                (run, folder, "label mismatch")
            for subset, result in metrics.items():
                if subset == "_meta":
                    continue
                rows = rows_for_subset(scores, subset)
                observed = roc_auc_score(rows.label, rows.p_fake)
                assert len(rows) == result["n"], (run, folder, subset, "count mismatch")
                assert abs(observed - result["auc"]) < 1e-9, (run, folder, subset, "AUC mismatch")
                ap = average_precision_score(rows.label, rows.p_fake)
                assert abs(ap - result["ap"]) < 1e-9, (run, folder, subset, "AP mismatch")
                predicted = (rows.p_fake.to_numpy() >= result["threshold"]).astype(int)
                tn, fp, fn, tp = confusion_matrix(rows.label, predicted, labels=[0, 1]).ravel()
                sensitivity = tp / (tp + fn)
                specificity = tn / (tn + fp)
                precision = tp / (tp + fp) if tp + fp else 0.0
                f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
                checked = dict(TN=tn, FP=fp, FN=fn, TP=tp,
                               acc=(tp + tn) / len(rows), balanced_acc=(sensitivity + specificity) / 2,
                               precision=precision, recall=sensitivity, specificity=specificity, f1=f1)
                for metric, value in checked.items():
                    assert abs(value - result[metric]) < 1e-9, (run, folder, subset, metric, "mismatch")
                records.append(dict(head=cfg["head"], seed=cfg["seed"], condition=tag,
                                    subset=subset, auc=observed, n=len(rows),
                                    n_real=int((rows.label == 0).sum()), n_fake=int((rows.label == 1).sum()),
                                    balanced_acc=result["balanced_acc"], f1=result["f1"],
                                    ap=result["ap"], auc_ci_low=result["auc_ci95"][0],
                                    auc_ci_high=result["auc_ci95"][1]))

    table = pd.DataFrame(records)
    table.to_csv(out / "audited_metrics.csv", index=False)
    pd.DataFrame(training).to_csv(out / "training_summary.csv", index=False)
    primary = table[(table.condition == "normal") &
                    (table.subset.isin(["ffpp_test_c23_all", "celebdf_all"]))]
    summary = primary.groupby(["subset", "head"]).agg(
        mean_auc=("auc", "mean"), sd_auc=("auc", "std"),
        mean_balanced_acc=("balanced_acc", "mean"),
        sd_balanced_acc=("balanced_acc", "std"),
        mean_f1=("f1", "mean"), sd_f1=("f1", "std"),
        n_seeds=("seed", "nunique")
    ).reset_index()
    assert (summary.n_seeds == 3).all(), "All three seeds are required"
    summary.to_csv(out / "primary_summary.csv", index=False)

    pivot = table.pivot(index=["head", "seed", "subset"], columns="condition", values="auc")
    pivot["shuffle_delta"] = pivot["shuffled"] - pivot["normal"]
    pivot.reset_index().to_csv(out / "shuffle_effect.csv", index=False)

    heads = ["frame_mean", "lstm", "lstm_attn"]
    celeb_rows = expected[expected.dataset == "celebdf"]
    official = celeb_rows.official_test.astype(str).str.lower().eq("true").all()
    names = ["FF++ c23 test", "Celeb-DF test list" if official else "Celeb-DF selected subset"]
    keys = ["ffpp_test_c23_all", "celebdf_all"]
    colors = ["#146C94", "#D05B35", "#65823C"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for j, head in enumerate(heads):
        xs = np.arange(2) + (j - 1) * 0.22
        vals = [primary[(primary["head"] == head) & (primary.subset == key)].sort_values("seed").auc.values
                for key in keys]
        ax.scatter(np.repeat(xs, 3), np.concatenate(vals), color=colors[j], alpha=0.55, s=26)
        means = [float(v.mean()) for v in vals]
        sds = [float(v.std(ddof=1)) for v in vals]
        ax.errorbar(xs, means, yerr=sds, fmt="o", color=colors[j], capsize=4,
                    markersize=8, linewidth=1.6, label=head.replace("_", " "))
    ax.set_xticks(range(2), names)
    ax.set_ylabel("Video-level AUROC")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "auc_by_seed.png", dpi=220)
    fig.savefig(out / "auc_by_seed.svg")
    plt.close(fig)
    print(summary.to_string(index=False))
    print(f"Audited {len(table)} subset results; wrote {out}")


if __name__ == "__main__":
    main()
