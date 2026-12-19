#!/usr/bin/env python3
"""aggregate.py -- mean +- std of AUC over seeds for every (head, subset). Writes results_table.csv/.tex
  python aggregate.py --runs_dir runs [--tag ""]"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs_dir", default="runs")
ap.add_argument("--tag", default="")
a = ap.parse_args()
sub = "eval" + (f"_{a.tag}" if a.tag else "")
rows = []
for f in glob.glob(os.path.join(a.runs_dir, "*", sub, "metrics.json")):
    r = json.load(open(f))
    meta = r.pop("_meta")
    for k, v in r.items():
        rows.append(dict(head=meta["head"], seed=meta["seed"], subset=k, auc=v["auc"], n=v["n"]))
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no metrics.json found")
t = df.groupby(["subset", "head"]).auc.agg(["mean", "std", "count"]).reset_index()
t["AUC"] = t.apply(lambda r: f"{r['mean']:.3f} ± {0 if np.isnan(r['std']) else r['std']:.3f} (n={int(r['count'])})", axis=1)
wide = t.pivot(index="subset", columns="head", values="AUC")
print(wide.to_string())
wide.to_csv(os.path.join(a.runs_dir, f"results_table{'_'+a.tag if a.tag else ''}.csv"))
open(os.path.join(a.runs_dir, f"results_table{'_'+a.tag if a.tag else ''}.tex"), "w").write(wide.to_latex())
