# Code

Run all commands from this folder.

| Script | Purpose |
|---|---|
| `build_manifest.py` | Builds the video manifest. Assigns FF++ videos to train/val/test by connected components of source/target identities (seed 42), checks that no group crosses splits, and adds the Celeb-DF (v2) test list |
| `preprocess.py` | Samples 16 frames per video (`--sampling uniform` or `contiguous`), detects faces with MTCNN, saves 160×160 crops, and writes `<manifest>_ready.csv` plus a per-video detection log |
| `train.py` | Trains one model (`--head frame_mean`, `lstm` or `lstm_attn`, or a diagnostic head: `frame_mean_ln`, `lstm_mean` or `attn_frames`). Selects the epoch and threshold on FF++ validation data |
| `evaluate.py` | Scores the FF++ test split and the Celeb-DF test list. Writes metrics with group-bootstrap intervals. `--shuffle_frames` permutes the test frames |
| `run_all.py` | Trains and evaluates the three main heads for the given seeds. Resumable |
| `run_revision.py` | Runs the revision experiments, phases A–G (see the docstring). Resumable |
| `paper_analysis.py`, `revision_analysis.py`, `aggregate.py`, `metrics_utils.py` | Summary tables, paired tests (DeLong, paired *t*) and bootstrap intervals |
| `cost_analysis.py` | Parameter counts, MACs per clip and latency |
| `plot_training_curves.py`, `plot_method_diagram.py` | Fig. 1 of the paper and the README diagram |
| `common.py`, `augment.py` | Models, data loading and training augmentation |
| `make_release.py` | Copies results into a public folder with local paths removed |
| `requirements_lock.txt` | Exact package versions used; `requirements.txt` lists the direct dependencies |

## Expected dataset layout

`build_manifest.py` accepts either of two FF++ layouts. The paper's runs used the first one, the flat c23 download:

```
<FF++ root>/original/000.mp4 ...
<FF++ root>/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/000_003.mp4 ...
```

or the official layout:

```
<FF++ root>/original_sequences/youtube/c23/videos/000.mp4 ...
<FF++ root>/manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/videos/000_003.mp4 ...
```

Other folders in the FF++ download, such as `DeepFakeDetection` and `FaceShifter`, are ignored. Celeb-DF (v2):

```
<Celeb-DF root>/Celeb-real/  <Celeb-DF root>/YouTube-real/  <Celeb-DF root>/Celeb-synthesis/
<Celeb-DF root>/List_of_testing_videos.txt
```

## Smoke test

Run this before a long job. It checks that the pipeline completes without errors. Its numbers are meaningless.

```
python preprocess.py --manifest manifest_official.csv --out_dir smoke_crops --limit_per_dataset 6 --ready_out smoke_ready.csv
python train.py --manifest smoke_ready.csv --crop_root smoke_crops --head lstm_attn --epochs 1 --max_train 32 --num_workers 0 --out_dir runs_smoke/x
python evaluate.py --manifest smoke_ready.csv --crop_root smoke_crops --run_dir runs_smoke/x --n_boot 50 --num_workers 0
```

Success means there is no traceback and `runs_smoke/x/eval/metrics.json` exists.

## Notes

- On a GPU with less than 8 GB, `--backbone resnet18` reduces memory use. The paper's main results use ResNeXt-50 with batch size 2.
- On Windows, use `--num_workers 0` if the DataLoader fails. All reported runs used `--num_workers 0`.
- Training augmentation is seeded per run, so augmentations differ across epochs and stay reproducible (see `SUPPLEMENTARY.md`, S5).
