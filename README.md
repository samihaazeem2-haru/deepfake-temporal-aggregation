# Frame Averaging Versus Recurrent Aggregation for Video Face Forgery Detection

Code, split manifests and per-video scores for the ICACS'27 paper:

> Asma Basharat and Samiha Azeem, "Frame Averaging Versus Recurrent Aggregation for Video Face Forgery Detection:
> A Controlled Comparison on FaceForensics++ and Celeb-DF," ICACS 2027 (paper 4041).

![Method: 16 face crops pass through a shared ResNeXt-50 frame encoder, then one of three aggregation heads (mean pooling, LSTM final output, LSTM with attention pooling), then a linear classifier that labels the video real or fake](figures/methodology.png)

The diagram is drawn by `code/plot_method_diagram.py`. It illustrates the setup and is not a figure in the paper.

## What the study does

Three video-level heads share one ImageNet-pretrained ResNeXt-50 frame encoder:

- mean pooling of frame features;
- a one-layer LSTM read out at its final output;
- the same LSTM with attention pooling.

All three use identical 16-frame face clips, data, optimizer settings and five training seeds. They are trained on a group-disjoint split derived from FF++ c23. Each is tested on that split's FF++ test set and on the 518-video Celeb-DF (v2) test list.

Video-level AUROC, mean ± sample SD over five seeds:

| Head | FF++ c23 test | Celeb-DF (v2) test list |
|---|---|---|
| Frame mean | **0.896 ± 0.009** | **0.757 ± 0.016** |
| LSTM (final output) | 0.673 ± 0.017 | 0.509 ± 0.049 |
| LSTM + attention | 0.811 ± 0.035 | 0.690 ± 0.058 |

Mean pooling had the highest AUROC in every seed on both test sets. The paper also reports:

- post hoc paired tests;
- per-method and frame-shuffle results;
- diagnostic heads that separate normalization, recurrence and readout;
- sensitivity runs (per-head learning rates, contiguous clips, longer training, all training fakes, ResNet-18);
- the parameter and compute cost of each head.

## Repository layout

| Path | Contents |
|---|---|
| `SUPPLEMENTARY.md` | Material moved out of the 6-page paper: per-seed AUROCs with bootstrap intervals (Table S1), per-seed plot (Fig. S1), per-seed shuffle changes (Table S2), data counts (Table S3), per-method shuffled AUROCs (Table S4), method details (S5), shortened Discussion text (S6), sensitivity runs with SDs (Table S7) |
| `figures/` | Fig. 1 of the paper (training curves), Fig. S1 (per-seed AUROC) and the method diagram |
| `code/` | Manifest building, face extraction, training, evaluation, analysis and plotting scripts; see `code/README.md` |
| `manifests/` | Split manifests (video IDs, labels, groups, splits; no local paths), one ID list per split, and `SHA256SUMS.txt` |
| `results/runs_final/` | Primary models, three heads × seeds 0–2 (seeds 3–4 are in `results/runs_rev/seeds/`) |
| `results/runs_rev/` | Runs added during revision: extra seeds, diagnostic heads, learning-rate sweep, contiguous clips, all fakes, longer training, ResNet-18 |
| `results/paper_artifacts*/` | Summary tables and figures computed from the runs; every number in the paper can be traced to these CSV files |
| `results/preprocessing/` | Face-extraction configuration and per-video detection logs |
| `results/historical/`, `results/logs/` | Earlier runs and console logs, kept as an audit record. No number in the paper comes from `historical/` |

Each run folder contains:

| File | Contents |
|---|---|
| `config.json` | Exact arguments, software version, GPU |
| `history.csv` | Per-epoch training and validation loss and validation AUROC |
| `threshold.json` | Threshold chosen on FF++ validation data |
| `val_scores.csv` | Per-video validation scores |
| `eval/` | Test metrics and per-video scores |
| `eval_shuf/` | The same, with test frames permuted |

## Data

FaceForensics++ and Celeb-DF (v2) are not redistributed. Request them from their providers and follow their terms of use. This repository does not include:

- videos or face crops;
- model checkpoints (`*.pt`, about 90 MB each).

## Reproducing the results

Environment: Python 3.11 with the CUDA 12.1 build of PyTorch 2.2.2. All results were produced on one NVIDIA RTX 4070.

```
pip install -r code/requirements_lock.txt
cd code
python build_manifest.py --ffpp_root <FF++ root> --celebdf_root <Celeb-DF v2 root> \
       --ffpp_compressions c23 \
       --celebdf_test_list <Celeb-DF v2 root>/List_of_testing_videos.txt --out manifest_official.csv
# Video IDs, splits, groups and labels must match ../manifests/manifest_main.csv (hash in ../manifests/SHA256SUMS.txt).
python preprocess.py --manifest manifest_official.csv --out_dir crops
python run_all.py --manifest manifest_official_ready.csv --crop_root crops --runs_dir runs_final \
       --seeds 0 1 2 --batch_size 2 --num_workers 0
python paper_analysis.py --runs-dir runs_final --out-dir paper_artifacts

# Revision experiments (several GPU hours). Phase D also needs contiguous crops:
#   python preprocess.py --manifest manifest_official.csv --out_dir crops_contig --sampling contiguous \
#          --ready_out manifest_contig_ready.csv
python run_revision.py --phases A B C D E F G
python revision_analysis.py
python plot_training_curves.py
python cost_analysis.py --out paper_artifacts_rev/compute_cost.csv --latency
```

Protocol notes:

- The FF++ split uses connected components of source/target identities with seed 42. It is not the official FF++ split.
- Label 1 means fake.
- Checkpoints and decision thresholds are chosen on FF++ validation data only.
- The FF++ test split and Celeb-DF are never used for any choice.

## Citation

See `CITATION.cff`. Add the DOI here once the proceedings are published.

## License

The code is released for research use. The manifests list video identifiers only. No video or face crop from
FaceForensics++ or Celeb-DF is redistributed.
