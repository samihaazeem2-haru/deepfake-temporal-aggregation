# Supplementary Material — ICACS'27 Submission #4041

**Frame Averaging Versus Recurrent Aggregation for Video Face Forgery Detection: A Controlled Comparison on FaceForensics++ and Celeb-DF**

This file holds material moved out of the paper to meet the 6-page limit. The numbers are copied unchanged from the revised manuscript before shortening. Section and table numbers like "Sec. V-A" refer to the camera-ready paper.

---

## Table S1. AUROC for each seed with percentile 95% group-bootstrap intervals

Referenced from Sec. V-A. This was Table III of the revised manuscript.

The intervals use 1,000 resamples. FF++ intervals resample the 75 connected components of the test split, and Celeb-DF intervals resample 124 filename-prefix groups. Intervals condition on the trained model and do not capture training-seed variability.

| Head | Seed | FF++ c23 [95% int.] | Celeb-DF [95% int.] |
|---|---|---|---|
| Frame mean | 0 | 0.881 [0.857, 0.907] | 0.734 [0.685, 0.786] |
| | 1 | 0.904 [0.883, 0.925] | 0.755 [0.710, 0.798] |
| | 2 | 0.895 [0.867, 0.923] | 0.778 [0.737, 0.822] |
| | 3 | 0.900 [0.879, 0.923] | 0.757 [0.714, 0.798] |
| | 4 | 0.899 [0.873, 0.924] | 0.762 [0.717, 0.806] |
| LSTM | 0 | 0.654 [0.618, 0.693] | 0.569 [0.515, 0.621] |
| | 1 | 0.656 [0.625, 0.690] | 0.514 [0.451, 0.575] |
| | 2 | 0.677 [0.646, 0.709] | 0.443 [0.387, 0.500] |
| | 3 | 0.691 [0.663, 0.719] | 0.482 [0.432, 0.529] |
| | 4 | 0.686 [0.654, 0.717] | 0.539 [0.479, 0.596] |
| LSTM + attention | 0 | 0.827 [0.794, 0.859] | 0.729 [0.680, 0.780] |
| | 1 | 0.790 [0.760, 0.823] | 0.598 [0.546, 0.649] |
| | 2 | 0.866 [0.845, 0.890] | 0.741 [0.696, 0.788] |
| | 3 | 0.782 [0.752, 0.811] | 0.709 [0.662, 0.758] |
| | 4 | 0.792 [0.765, 0.822] | 0.675 [0.615, 0.732] |

Selected checkpoints occurred at epochs 7–12 for mean pooling, 7–12 for the LSTM, and 5–12 for the LSTM with attention.

## Figure S1. Video-level AUROC by head and test set

Referenced from Sec. V-A. This was Fig. 1 of the revised manuscript. File: [`figures/auc_by_seed.pdf`](figures/auc_by_seed.pdf).

Small translucent points are the individual training seeds (0–4). Large points and bars show the mean and sample standard deviation over the five seeds. The bars are not the group-bootstrap intervals of Table S1.

## Table S2. Change in AUROC after deterministic test-frame permutation, by seed

Referenced from Sec. V-D. This was Table VI of the revised manuscript.

Values are shuffled minus ordered, so negative values mean lower AUROC after shuffling. Frame mean is unchanged (0.000) in every seed.

| Head | Test | Seed 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| LSTM | FF++ | −0.041 | −0.029 | −0.043 | −0.031 | −0.045 |
| | Celeb-DF | −0.009 | +0.005 | +0.011 | −0.003 | −0.034 |
| LSTM + attn. | FF++ | −0.002 | +0.008 | −0.001 | −0.001 | −0.013 |
| | Celeb-DF | +0.010 | +0.026 | −0.009 | +0.022 | +0.011 |

## Table S3. Videos in the analysis manifests

This was Table I of the revised manuscript. Every count is also given in the text of Sec. III-A. FF++ counts reflect training-set subsampling and the derived connected-component split.

| Dataset | Split (role) | Real | Manip. | Total |
|---|---|---|---|---|
| FF++ c23 | Training | 700 | 700 | 1,400 |
| FF++ c23 | Validation | 150 | 600 | 750 |
| FF++ c23 | Test | 150 | 600 | 750 |
| Celeb-DF (v2) | Distributed test list | 178 | 340 | 518 |

## Table S4. FF++ c23 test AUROC by manipulation method, ordered and shuffled

Referenced from Table III. This holds the shuffled columns of the per-method table in the revised manuscript.

Values are mean ± sample SD over five seeds. "Change" is the mean of the per-seed differences (shuffled minus ordered). "Seeds lower" counts the seeds whose AUROC fell after shuffling. Frame mean is unchanged by permutation: 0.907 ± 0.014 (Deepfakes), 0.927 ± 0.008 (Face2Face), 0.914 ± 0.009 (FaceSwap) and 0.835 ± 0.015 (NeuralTextures). Each row pairs 150 manipulated videos with the same 150 real test videos, so rows are correlated.

| Method | Head | Ordered | Shuffled | Change | Seeds lower |
|---|---|---|---|---|---|
| Deepfakes | LSTM | 0.686 ± 0.013 | 0.658 ± 0.019 | −0.028 | 5/5 |
| Deepfakes | LSTM + attention | 0.843 ± 0.028 | 0.843 ± 0.026 | −0.001 | 2/5 |
| Face2Face | LSTM | 0.699 ± 0.023 | 0.658 ± 0.023 | −0.041 | 5/5 |
| Face2Face | LSTM + attention | 0.860 ± 0.027 | 0.850 ± 0.035 | −0.010 | 5/5 |
| FaceSwap | LSTM | 0.677 ± 0.033 | 0.634 ± 0.031 | −0.042 | 5/5 |
| FaceSwap | LSTM + attention | 0.792 ± 0.049 | 0.795 ± 0.046 | +0.003 | 3/5 |
| NeuralTextures | LSTM | 0.630 ± 0.011 | 0.590 ± 0.006 | −0.040 | 5/5 |
| NeuralTextures | LSTM + attention | 0.750 ± 0.040 | 0.750 ± 0.039 | 0.000 | 3/5 |

---

## S5. Method details shortened in the paper

These are the details removed from the paper. The wording is kept except where a list made them easier to read, and every number is unchanged.

**Training augmentation (Sec. III-B).** Training augmentation applies one random transformation to all frames of a clip. The transformations and their probabilities are:
- horizontal reflection (probability 0.5);
- a random crop covering 85–100% of the stored crop, resized back;
- down- and up-scaling to 40–80% of the crop size (0.3);
- JPEG recompression at quality 30–89 (0.3);
- a brightness–contrast change with multiplier 0.8–1.2 and offset −20 to 20 pixel values (0.5).

**Pixel normalization (Sec. III-B).** Pixel values are divided by 255 and normalized with the ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

**Model size (Sec. III-C).** The mean, LSTM, and LSTM-with-attention models have 22.98, 28.23, and 28.36 million parameters, respectively.

**Face-detection coverage (Sec. III-B).** Direct face detections were obtained for 99.9% of sampled frames in real Celeb-DF videos, and for 100% in manipulated Celeb-DF videos and in both FF++ classes.

**Attention scoring (Sec. III-C).** The implementation also adds a scalar bias to e_t. It cancels in the softmax and is omitted from the equations. Attention weights are not treated as an explanation of manipulation evidence.

**Augmentation-seeding audit (Sec. III-E).** With zero data-loading workers, an earlier set of runs gave each training video the same augmentation in every epoch. This happened because the augmentation seed was derived from a constant process-level seed and the video index. Augmentation now draws from the seeded PyTorch generator on each visit, so augmentations vary across epochs and remain reproducible. No earlier run contributes to any reported result.

**Additional experiments (Sec. III-F).** In the contiguous-clip runs, face extraction otherwise followed Sec. III-B. These experiments were defined after the reviews and after the primary results were known, so they are sensitivity analyses, not confirmatory tests.

**Evaluation (Sec. IV).**
- Evaluation uses batch size two.
- Average precision, accuracy, precision, recall and specificity for each seed are provided in this repository.
- All reported metrics and thresholds were recomputed independently from the stored manifests and score files and matched the stored values.
- The bootstrap intervals describe test-sample variation for a fixed trained model, not variability across training seeds. Seed variability can be substantial in deep learning comparisons (X. Bouthillier et al., "Accounting for variance in machine learning benchmarks," *Proc. MLSys*, vol. 3, 2021).

**Compute measurement (Sec. IV, Sec. V-G).**
- Parameter counts were taken from the models.
- For the LSTM, MACs were counted analytically as 4H(D+H) per time step, with input size D and H = 512 hidden units, because the PyTorch FLOP counter does not record the fused LSTM kernel.
- Latency is the median of 200 timed forward passes at batch size two after 30 warm-up passes, with bfloat16 autocasting and the LSTM in float32.
- Measured latency per clip was 4.39 ms for mean pooling and 4.57–4.60 ms for the recurrent heads.

## S6. Discussion text shortened in the paper

These sentences are unchanged from the revised manuscript. They follow "Separate learning rates for each head did not change the ranking, but they changed the size of the gap" (Sec. VI, fourth paragraph).

> The attention head gained most from tuning, and its FF++ deficit to mean pooling fell from 0.066 to 0.016 (seeds 0–2), with one seed within 0.001; its Celeb-DF deficit fell from 0.067 to 0.024. The plain LSTM did not improve.

> The 700 training fakes per run, 175 per method, keep the classes balanced and the epoch short, but they also limit absolute performance. With all 2,800 training fakes every head improved on both test sets.

The following sentences were also removed from the camera-ready paper to meet the page limit. They are unchanged.

> Tuning raised the FF++ AUROC of mean pooling without improving its Celeb-DF AUROC, so a better in-domain score did not always carry over to the external test. (Sec. VI, fourth paragraph.)

> The plain LSTM's best validation AUROC was close to its FF++ test AUROC, so its shortfall is not only a failure to transfer to Celeb-DF. (Sec. VI, second paragraph.)

> Earlier and recent work has reported benefits from temporal modeling, and other methods pursue generalization through spatial cues or training data (L. Li et al., "Face X-ray for more general face forgery detection," *Proc. IEEE/CVF CVPR*, 2020; K. Shiohara and T. Yamasaki, "Detecting deepfakes with self-blended images," *Proc. IEEE/CVF CVPR*, 2022). (Sec. VI, last paragraph.)

> Automatic selection of the largest face and reuse of nearby boxes can introduce errors that were not manually audited. (Sec. VII.)

## Table S7. Sensitivity runs with sample standard deviations

Referenced from Table V, which reports means only. Values are mean ± sample SD over the listed seeds; runs with one seed give a single value. Learning rates are encoder/head. All choices used FF++ validation data only.

| Condition | Encoder | Seeds | Frame mean FF++ | Frame mean Celeb-DF | LSTM FF++ | LSTM Celeb-DF | LSTM + attn. FF++ | LSTM + attn. Celeb-DF |
|---|---|---|---|---|---|---|---|---|
| Primary (uniform, 12 epochs) | ResNeXt-50 | 0–2 | 0.893 ± 0.012 | 0.756 ± 0.022 | 0.662 ± 0.013 | 0.508 ± 0.063 | 0.828 ± 0.038 | 0.689 ± 0.079 |
| Tuned learning rates | ResNeXt-50 | 0–2 | 0.930 ± 0.002 | 0.747 ± 0.011 | 0.689 ± 0.013 | 0.528 ± 0.060 | 0.914 ± 0.014 | 0.723 ± 0.012 |
| Contiguous 16-frame clips | ResNeXt-50 | 0–2 | 0.845 ± 0.002 | 0.678 ± 0.043 | 0.724 ± 0.012 | 0.561 ± 0.019 | 0.808 ± 0.011 | 0.665 ± 0.013 |
| 24 epochs, patience 8 | ResNeXt-50 | 0 | 0.914 | 0.756 | 0.694 | 0.526 | 0.880 | 0.746 |
| All 2,800 training fakes | ResNeXt-50 | 0 | 0.922 | 0.796 | 0.750 | 0.636 | 0.938 | 0.786 |
| ResNet-18 encoder | ResNet-18 | 0–2 | 0.836 ± 0.010 | 0.699 ± 0.023 | 0.660 ± 0.003 | 0.559 ± 0.010 | 0.801 ± 0.004 | 0.680 ± 0.013 |

Selected learning-rate pairs: frame mean 5×10⁻⁵/10⁻³; LSTM 5×10⁻⁵/2×10⁻⁴; LSTM + attention 5×10⁻⁵/10⁻³.
