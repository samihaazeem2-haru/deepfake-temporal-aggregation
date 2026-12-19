#!/usr/bin/env python3
"""
build_manifest.py -- scan the downloaded datasets and write ONE manifest.csv.

Label convention everywhere in this package:  1 = FAKE (positive class),  0 = REAL.

Protocol implemented (cross-dataset):
  * FaceForensics++ -> train / val / test, split by identity-connected component (a real video and every
                     fake made from it always share a split). Official split json files are used if given.
                     Train: one compression (default c23). Val/test: every compression you have (robustness).
  * Celeb-DF v2     -> ONLY an unseen external test set (never trained on).
  * DFDC (optional) -> same group-safe split as FF++ if you ever add it with --dfdc_root.

Columns: video_id, path, dataset, label, group, split, method, compression, official_test, part
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- DFDC
def dfdc_rows(root, seed, max_real, fake_per_real, split_frac):
    rows = []
    metas = sorted(os.path.join(r, "metadata.json") for r, _, fs in os.walk(root) if "metadata.json" in fs)
    if not metas:
        raise SystemExit(f"No metadata.json found under {root}. The group-safe split needs the DFDC metadata "
                         f"(each chunk folder has one). Tell me your folder layout (`ls`) and I will adapt.")
    for mp in metas:
        d = os.path.dirname(mp)
        meta = json.load(open(mp))
        for name, info in meta.items():
            p = os.path.join(d, name)
            if not os.path.exists(p):
                continue
            stem = os.path.splitext(name)[0]
            fake = str(info.get("label", "")).upper() == "FAKE"
            orig = os.path.splitext(info.get("original") or name)[0]
            rows.append(dict(video_id=f"dfdc_{stem}", path=p, dataset="dfdc", label=int(fake),
                             group=f"dfdc_{orig if fake else stem}", method="dfdc_fake" if fake else "real",
                             compression="raw", official_test=False, part=os.path.basename(d)))
    df = pd.DataFrame(rows)
    print(f"[dfdc] found {len(df)} videos in {len(metas)} chunks: {int((df.label==0).sum())} real, "
          f"{int((df.label==1).sum())} fake")
    reals, fakes = df[df.label == 0], df[df.label == 1]
    if max_real and len(reals) > max_real:
        reals = reals.sample(max_real, random_state=seed)
    n_fake = int(round(len(reals) * fake_per_real))
    if len(fakes) > n_fake:
        fakes = fakes.sample(n_fake, random_state=seed)
    df = pd.concat([reals, fakes]).reset_index(drop=True)
    # group-level split
    groups = np.array(sorted(df.group.unique()))
    rng = np.random.default_rng(seed)
    groups = groups[rng.permutation(len(groups))]
    n_tr, n_va = int(split_frac[0] * len(groups)), int(split_frac[1] * len(groups))
    gmap = {}
    for i, g in enumerate(groups):
        gmap[g] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    df["split"] = df.group.map(gmap)
    return df


# ----------------------------------------------------------------------------- FF++
def ffpp_rows(root, comps, seed, splits_dir, split_frac, train_comp, train_fake_per_real):
    """FF++ is the TRAINING dataset. Splits are by identity-connected component: every id that is linked
    (as source or target) to another id through any fake video ends up in the same split, so a real video and
    all fakes made from it can never straddle train/val/test."""
    # Support the flat FaceForensics++_C23 download.
    # Keep the four manipulation methods specified in the experiment protocol.
    methods = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
    files = []

    def collect(folder, method, compression):
        expected = r"\d{3}" if method == "real" else r"\d{3}_\d{3}"
        for p in sorted(glob.glob(os.path.join(folder, "*.mp4"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            if re.fullmatch(expected, stem):
                files.append((os.path.abspath(p), method, compression, stem))

    if os.path.isdir(os.path.join(root, "original")):
        collect(os.path.join(root, "original"), "real", "c23")
        for method in methods:
            collect(os.path.join(root, method), method, "c23")
    else:
        for folder in sorted(glob.glob(os.path.join(root, "original_sequences", "youtube", "*"))):
            collect(os.path.join(folder, "videos"), "real", os.path.basename(folder))
        for method in methods:
            for folder in sorted(glob.glob(os.path.join(root, "manipulated_sequences", method, "*"))):
                collect(os.path.join(folder, "videos"), method, os.path.basename(folder))

    files = [f for f in files if not comps or f[2] in comps]
    if not files:
        raise SystemExit(f"No FF++ videos under {root} (expected original_sequences/youtube/<comp>/videos/*.mp4 and "
                         f"manipulated_sequences/<method>/<comp>/videos/*.mp4). Send me a directory listing.")
    if train_comp not in {f[2] for f in files}:
        raise SystemExit(f"--ffpp_train_compression {train_comp} not found; available: {sorted({f[2] for f in files})}")
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, _, stem in files:
        ids = stem.split("_")
        for i in ids:
            parent.setdefault(i, i)
        if len(ids) == 2:
            parent[find(ids[0])] = find(ids[1])
    comp_of = {i: find(i) for i in parent}
    if splits_dir:
        id2split = {}
        for sp in ("train", "val", "test"):
            for a_, b_ in json.load(open(os.path.join(splits_dir, f"{sp}.json"))):
                id2split[a_] = sp
                id2split[b_] = sp
        miss = [i for i in parent if i not in id2split]
        if miss:
            raise SystemExit(f"{len(miss)} video ids are missing from the official split files, e.g. {miss[:5]}")
    else:
        roots = np.array(sorted(set(comp_of.values())))
        roots = roots[np.random.default_rng(seed).permutation(len(roots))]
        n_tr, n_va = int(split_frac[0] * len(roots)), int(split_frac[1] * len(roots))
        rs = {r: ("train" if i < n_tr else ("val" if i < n_tr + n_va else "test")) for i, r in enumerate(roots)}
        id2split = {i: rs[comp_of[i]] for i in parent}
    rows = []
    for p, m, c, stem in files:
        ids = stem.split("_")
        sp = id2split[ids[0]]
        if len(ids) == 2 and id2split[ids[1]] != sp:
            raise SystemExit(f"fake {stem} spans two splits; the split files are inconsistent")
        rows.append(dict(video_id=f"ffpp_{m}_{c}_{stem}", path=p, dataset="ffpp", label=int(m != "real"),
                         group=f"ffpp_{comp_of[ids[0]]}", split=sp, method=m, compression=c,
                         official_test=False, part=""))
    df = pd.DataFrame(rows)
    # training set: only the training compression; fakes balanced across methods (val/test keep everything)
    tr = df[(df.split == "train") & (df.compression == train_comp)]
    rest = df[df.split != "train"]
    if train_fake_per_real > 0:
        reals, fakes = tr[tr.label == 0], tr[tr.label == 1]
        meths = sorted(fakes.method.unique())
        per = int(round(len(reals) * train_fake_per_real / max(1, len(meths))))
        fakes = pd.concat([fakes[fakes.method == m].sample(min(per, int((fakes.method == m).sum())), random_state=seed)
                           for m in meths])
        tr = pd.concat([reals, fakes])
    df = pd.concat([tr, rest], ignore_index=True)
    print(f"[ffpp] {len(df)} videos; methods={sorted(set(df.method) - {'real'})}; compressions={sorted(df.compression.unique())}; "
          f"split source={'official json' if splits_dir else 'derived (identity components, seed %d)' % seed}")
    return df


# ----------------------------------------------------------------------------- Celeb-DF
def celebdf_rows(root, test_list, fake_max, seed):
    entries = []
    for sub, lab in (("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)):
        for p in sorted(glob.glob(os.path.join(root, sub, "*.mp4"))):
            entries.append(dict(path=p, rel=f"{sub}/{os.path.basename(p)}", label=lab, subdir=sub))
    if not entries:
        raise SystemExit(f"No Celeb-DF videos under {root} (expected Celeb-real/, YouTube-real/, Celeb-synthesis/).")
    df = pd.DataFrame(entries)
    if test_list:
        official = set()
        for line in open(test_list):
            t = line.split()
            if t:
                official.add(t[-1].replace("\\", "/"))
        df = df[df.rel.isin(official)]
        print(f"[celebdf] official test list keeps {len(df)} videos")
        df["official_test"] = True
    else:
        reals, fakes = df[df.label == 0], df[df.label == 1]
        if len(fakes) > fake_max:
            fakes = fakes.sample(fake_max, random_state=seed)
        df = pd.concat([reals, fakes])
        df["official_test"] = False
    out = pd.DataFrame(dict(
        video_id=df.apply(lambda r: "celebdf_" + r.subdir + "_" + os.path.splitext(os.path.basename(r.path))[0], axis=1),
        path=df.path, dataset="celebdf", label=df.label,
        group=df.path.map(lambda p: "celebdf_" + os.path.splitext(os.path.basename(p))[0].split("_")[0]),
        split="external", method=df["subdir"].map(lambda s: "celeb_synthesis" if s == "Celeb-synthesis" else "real"),
        compression="raw", official_test=df.official_test, part=df["subdir"]))
    print(f"[celebdf] {len(out)} videos: {int((out.label==0).sum())} real, {int((out.label==1).sum())} fake")
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfdc_root")
    ap.add_argument("--ffpp_root")
    ap.add_argument("--celebdf_root")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dfdc_max_real", type=int, default=2000, help="cap on real DFDC videos (0 = no cap)")
    ap.add_argument("--dfdc_fake_per_real", type=float, default=1.0)
    ap.add_argument("--split_frac", type=float, nargs=2, default=[0.70, 0.15], help="train val (test = rest)")
    ap.add_argument("--ffpp_compressions", nargs="*", default=["c23"], help="compressions you have, e.g. c23 c40 raw")
    ap.add_argument("--ffpp_train_compression", default="c23")
    ap.add_argument("--ffpp_train_fake_per_real", type=float, default=1.0,
                    help="train only: fakes per real (spread over methods); 0 = keep all fakes")
    ap.add_argument("--ffpp_splits_dir", help="folder with official train.json/val.json/test.json (optional)")
    ap.add_argument("--celebdf_test_list", help="List_of_testing_videos.txt from Celeb-DF")
    ap.add_argument("--celebdf_fake_max", type=int, default=600)
    a = ap.parse_args()

    parts = []
    if a.dfdc_root:
        parts.append(dfdc_rows(a.dfdc_root, a.seed, a.dfdc_max_real, a.dfdc_fake_per_real, a.split_frac))
    if a.ffpp_root:
        parts.append(ffpp_rows(a.ffpp_root, a.ffpp_compressions, a.seed, a.ffpp_splits_dir, a.split_frac,
                               a.ffpp_train_compression, a.ffpp_train_fake_per_real))
    if a.celebdf_root:
        parts.append(celebdf_rows(a.celebdf_root, a.celebdf_test_list, a.celebdf_fake_max, a.seed))
    if not parts:
        raise SystemExit("Give at least one of --dfdc_root / --ffpp_root / --celebdf_root")
    m = pd.concat(parts, ignore_index=True)

    # ---- validity checks (hard failures) ----
    assert m.video_id.is_unique, "duplicate video_id"
    for ds in ("dfdc", "ffpp"):
        d = m[m.dataset == ds]
        if len(d):
            sets = {s: set(d[d.split == s].group) for s in ("train", "val", "test")}
            for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
                assert not (sets[x] & sets[y]), f"GROUP LEAKAGE in {ds} between {x} and {y}"
            print(f"[check] no {ds} group appears in more than one split: OK")
    m.to_csv(a.out, index=False)
    print("\n=== manifest summary ===")
    print(m.groupby(["dataset", "split", "compression", "label"]).size().unstack(fill_value=0).rename(
        columns={0: "real", 1: "fake"}))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
