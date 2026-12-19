#!/usr/bin/env python3
"""
make_release.py -- copy code, sanitized split manifests (with SHA-256 hashes) and all small result files into the
public repository folder. Model checkpoints (*.pt), face crops (*.npy) and videos are never copied.

  python make_release.py --repo ../deepsight-icacs27-4041
"""
import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = ["common.py", "train.py", "evaluate.py", "preprocess.py", "build_manifest.py", "augment.py", "metrics_utils.py",
        "aggregate.py", "run_all.py", "paper_analysis.py", "run_revision.py", "revision_analysis.py",
        "cost_analysis.py", "make_release.py", "requirements.txt"]
RUN_FILES = ["config.json", "history.csv", "threshold.json", "val_scores.csv", "eval/metrics.json", "eval/scores.csv",
             "eval_shuf/metrics.json", "eval_shuf/scores.csv", "eval/roc.png"]
KEEP_COLS = ["video_id", "dataset", "label", "group", "split", "method", "compression", "official_test", "part",
             "crop_path", "ok", "det_frac", "total_frames"]
ABS = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+[\\/]+(?:[^\\/\s\"']+[\\/]+)*?deepsight_v2[\\/]*")


def sanitize_text(s):
    return ABS.sub("", s)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_text(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.write_text(sanitize_text(Path(src).read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    except UnicodeDecodeError:
        shutil.copy2(src, dst)


def copy_run(src, dst):
    for f in RUN_FILES:
        s = Path(src) / f
        if s.exists():
            d = Path(dst) / f
            d.parent.mkdir(parents=True, exist_ok=True)
            (copy_text if s.suffix in (".json", ".csv") else shutil.copy2)(s, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()
    repo = Path(a.repo).resolve()

    # code
    for f in CODE:
        copy_text(HERE / f, repo / "code" / f)
    if (HERE / "requirements_lock.txt").exists():
        copy_text(HERE / "requirements_lock.txt", repo / "code" / "requirements_lock.txt")

    # manifests (no absolute paths) + hashes
    md = repo / "manifests"
    md.mkdir(exist_ok=True)
    out = {}
    for name, src in [("manifest_main.csv", "manifest_official_ready.csv"),
                      ("manifest_allfakes.csv", "manifest_allfakes_ready.csv"),
                      ("manifest_contiguous.csv", "manifest_contig_ready.csv")]:
        if not (HERE / src).exists():
            continue
        m = pd.read_csv(HERE / src)
        m = m[[c for c in KEEP_COLS if c in m.columns]].sort_values("video_id").reset_index(drop=True)
        m.to_csv(md / name, index=False, lineterminator="\n")
        out[name] = m
    ids = md / "split_ids"
    ids.mkdir(exist_ok=True)
    main = out["manifest_main.csv"]
    lists = {"ffpp_c23_train.txt": main[(main.dataset == "ffpp") & (main.split == "train")],
             "ffpp_c23_val.txt": main[(main.dataset == "ffpp") & (main.split == "val")],
             "ffpp_c23_test.txt": main[(main.dataset == "ffpp") & (main.split == "test")],
             "celebdf_v2_test_list.txt": main[main.dataset == "celebdf"]}
    if "manifest_allfakes.csv" in out:
        af = out["manifest_allfakes.csv"]
        lists["ffpp_c23_train_allfakes.txt"] = af[(af.dataset == "ffpp") & (af.split == "train")]
    for n, d in lists.items():
        (ids / n).write_text("\n".join(sorted(d.video_id)) + "\n", encoding="utf-8")
    lines = []
    for p in sorted(list(md.glob("*.csv")) + list(ids.glob("*.txt"))):
        lines.append(f"{sha256(p)}  {p.relative_to(md).as_posix()}")
    (md / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # results
    rd = repo / "results"
    for run in sorted((HERE / "runs_final").glob("*_s?")):
        copy_run(run, rd / "runs_final" / run.name)
    for f in ("results_table.csv", "results_table_shuf.csv", "results_table.tex", "results_table_shuf.tex"):
        if (HERE / "runs_final" / f).exists():
            copy_text(HERE / "runs_final" / f, rd / "runs_final" / f)
    for cfg in sorted((HERE / "runs_rev").rglob("config.json")):
        run = cfg.parent
        copy_run(run, rd / "runs_rev" / run.relative_to(HERE / "runs_rev"))
    for f in ("run_revision.log", "lr_sweep/selection.json"):
        if (HERE / "runs_rev" / f).exists():
            copy_text(HERE / "runs_rev" / f, rd / "runs_rev" / f)
    for folder in ("paper_artifacts", "paper_artifacts_rev"):
        for p in (HERE / folder).glob("*"):
            dst = rd / folder / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            (copy_text if p.suffix in (".csv", ".json", ".svg") else shutil.copy2)(p, dst)
    for hist in ("runs", "runs_corrected"):
        for cfg in sorted((HERE / hist).glob("*/config.json")):
            copy_run(cfg.parent, rd / "historical" / hist / cfg.parent.name)
    for log in ("runs_final.log", "runs_corrected.log"):
        if (HERE / log).exists():
            copy_text(HERE / log, rd / "logs" / log)
    for f in ("preprocess_config.json", "preprocess_log.jsonl", "preprocess_config_extra.json", "preprocess_log_extra.jsonl"):
        if (HERE / "crops" / f).exists():
            copy_text(HERE / "crops" / f, rd / "preprocessing" / "uniform" / f)
    for f in ("preprocess_config.json", "preprocess_log.jsonl"):
        if (HERE / "crops_contig" / f).exists():
            copy_text(HERE / "crops_contig" / f, rd / "preprocessing" / "contiguous" / f)
    print("release written to", repo)


if __name__ == "__main__":
    main()
