# Methodology

Technical details behind the [README](../README.md).

## 1. Data and preprocessing

- **Subjects:** `sub-038` is excluded (marked invalid, no BDI). The remaining 121 are 46 with BDI ≥ 13 and 75 with BDI ≤ 7; nobody falls in 8–12. All available resting-state runs are used, giving 10,288 windows.
- **Windows:** 8.0 s, non-overlapping, identical for both branches. Window features are averaged to one vector per subject.
- **Channels:** `HEOG`, `VEOG` and `EKG` are dropped. `EKG` is present in 71 subjects and stored as type `eeg` in the raw `.set` files, so it would otherwise leak into the common average reference. `CB1` and `CB2` are dropped because they have no coordinates. This leaves 62 channels: 60 scalp electrodes plus the `M1` and `M2` mastoids.

| | Branch A: `universal-brain` | Branch B: Welch PSD |
|---|---|---|
| Filtering | 0.1–75 Hz, 50/60 Hz harmonic notch | 0.5–45 Hz, 60 Hz harmonic notch |
| Sampling rate | 200 Hz | 200 Hz |
| Reference | Original online reference, as in pretraining | Common average |
| Scaling | Per-channel `RobustScaler`, clamped at ±20 | None before the classifier |
| Features | Frozen ViT-B encoder, 768 values | log10 relative power, 62 channels × 5 bands = 310 values |

Welch uses 2 s segments (`nperseg = 400`, 0.5 Hz resolution). Bands are delta 1–4, theta 4–8, alpha 8–13, beta 13–30 and gamma 30–45 Hz.

Two simpler references were added later:

- **5 band averages:** relative power averaged over the scalp, one value per band.
- **No EEG:** recruitment order (`Original_ID`), age, sex and number of windows. Recruitment order is left out when the task is to tell early from late recordings.

`ds003478` is not listed among the EEG pretraining studies in the installed `universal_brain/configs/eeg.yaml`.

## 2. Validation and statistics

- **Splits:** 5-fold stratified cross-validation repeated 10 times, always by subject. Small training sets are drawn from inside the training fold.
- **Classifier:** L2 logistic regression. Scaling and the regularization strength are fitted with a nested 3-fold search on training subjects only.
- **Leakage check:** [tests/test_leakage.py](../tests/test_leakage.py) confirms that random noise features score close to 0.50.
- **p-values and intervals:** the 50 splits overlap, so an ordinary paired t-test would be too optimistic. We use the Nadeau–Bengio correction, which scales the variance by `1/50 + n_test/n_train`, where `n_train` is the actual number of training subjects (24.2/80 at N = 80).
- **Unseen-period test:** this is a single split. Predictions are averaged over 20 inner-CV seeds, because one seed can move the AUROC by about 0.1. Intervals come from a bootstrap over test subjects, with the trained model held fixed.
- **Multiple comparisons:** no correction is applied anywhere.

**Do not use the balanced accuracy columns** in `fewshot_summary.csv` or `fewshot_summary_median.csv`. Regularization is chosen by AUROC, which only measures ranking. When several strengths tie, the strongest wins and predicted probabilities shrink toward the base rate of 0.38, so a fixed 0.50 cutoff is misleading. AUROC does not use a cutoff. Balanced accuracy computed correctly, with regularization chosen by log-loss, is in `task_suite/log_loss_selection.csv`.

## 3. Few-shot results

Mean ± SD over 50 splits, one mean vector per subject:

| Train N | Universal Brain | Classic PSD | Delta (95% CI) | p |
|---:|---:|---:|---:|---:|
| 15 | 0.654 ± 0.134 | 0.639 ± 0.128 | +0.015 (−0.319, +0.350) | 0.93 |
| 30 | 0.688 ± 0.106 | 0.652 ± 0.137 | +0.036 (−0.204, +0.277) | 0.76 |
| 50 | 0.694 ± 0.117 | 0.657 ± 0.118 | +0.037 (−0.115, +0.189) | 0.63 |
| 80 | 0.756 ± 0.107 | 0.689 ± 0.108 | +0.067 (−0.016, +0.151) | 0.11 |

The intervals are wide, above all at small N. These results do not show that the models are equivalent, only that this dataset cannot separate them. Using the median window instead of the mean gives the same picture: 0.744 vs 0.684 at N = 80 (p = 0.20).

## 4. Confounding audit

`Original_ID` runs from 507 to 628. Subjects 507–557 (50 people) are all controls, 602–628 (27) are all high-BDI, and 558–601 (44: 19 high, 25 low) are mixed. `Original_ID` alone predicts the group with an AUROC of 0.923 overall and 0.440 within the mixed window.

### Model comparisons

Full training folds, delta is `universal-brain` minus the baseline:

| Test | vs. Classic PSD (95% CI) | vs. 5 band averages (95% CI) |
|---|---:|---:|
| All subjects | +0.046 (−0.041, +0.133), p = 0.29 | +0.034 (−0.050, +0.117), p = 0.42 |
| Same period (44) | −0.098 (−0.312, +0.117), p = 0.36 | −0.115 (−0.303, +0.073), p = 0.23 |
| Train on 77, test on 44 | +0.072 (−0.078, +0.223) | +0.046 (−0.103, +0.192) |
| Train on 44, test on 77 | +0.101 (+0.019, +0.190) | +0.113 (+0.022, +0.213) |

The last row is the only comparison where `universal-brain` leads with an interval that excludes zero (0.755 vs 0.654 and 0.642). We do not treat it as a win: those 77 test subjects are completely separated by recruitment order, so a model that detects recording period can also score well there.

In the unseen-period test (train on 77, test on 44), `universal-brain` beats the no-EEG model by +0.204 (−0.021, +0.417). The evidence for an EEG signal that carries across periods is suggestive, not established.

### Choice of classifier

| Unseen period (train 77, test 44) | 5 band averages | Classic PSD | Universal Brain |
|---|---:|---:|---:|
| Logistic regression | 0.638 | 0.613 | 0.684 |
| kNN | 0.702 | 0.687 | 0.594 |
| Random forest | 0.644 | 0.636 | 0.636 |

### Recording period among controls

Among the 75 controls, `universal-brain` separates early from late recordings with an AUROC of 0.729 (p = 0.003 against chance), and Classic PSD with 0.644 (p = 0.06). The `universal-brain` score falls to 0.662 when regularization is chosen by log-loss.

An earlier README concluded that `universal-brain` is *more* sensitive to recording period than bandpower. The paired test does not support this (p = 0.35), so the claim has been withdrawn.

### Band power

Cohen's *d* of scalp-average relative power, with 95% bootstrap intervals:

| Band | High vs. low BDI, different periods (77) | High vs. low BDI, same period (44) | Late vs. early, controls only (75) |
|---|---:|---:|---:|
| Delta | +0.67 (+0.20, +1.23) | −0.22 (−0.81, +0.38) | +0.51 (+0.08, +0.97) |
| Theta | −0.58 (−1.08, −0.13) | −0.64 (−1.29, −0.06) | +0.08 (−0.36, +0.54) |
| Alpha | −0.84 (−1.39, −0.37) | +0.02 (−0.59, +0.61) | −0.45 (−0.89, −0.00) |
| Beta | +0.45 (−0.04, +0.98) | +0.82 (+0.26, +1.54) | −0.17 (−0.63, +0.27) |
| Gamma | +0.41 (−0.08, +0.89) | +0.38 (−0.20, +0.99) | +0.27 (−0.17, +0.74) |

Alpha and delta shift with recording period in the same direction as the apparent depression effect. The same-period intervals are wide, so a smaller alpha effect cannot be ruled out. The theta and beta findings are exploratory: the analysis was added after seeing the data, and beta can include muscle activity.

## 5. Where the numbers come from

| Results | Files in `results/ds003478/` | Code |
|---|---|---|
| Few-shot curve | `fewshot_*.csv` | `scripts/03_run_benchmark.py` |
| Period among controls, same period | `confounding_audit.csv` | `scripts/04_audit_confounding.py` |
| 5 band averages, no EEG, unseen period, classifiers, band power | `task_suite/*.csv`, `task_suite.png` | `scripts/05_run_task_suite.py`, `scripts/06_plot_task_suite.py` |

Scripts 04 and 05 use the extracted features written by script 03, which are not in the repository. After running script 03 with its default paths:

```bash
python scripts/04_audit_confounding.py --feature-bank outputs/ds003478/feature_bank.npz --participants-tsv data/cache/ds003478/participants.tsv
python scripts/05_run_task_suite.py --feature-bank outputs/ds003478/feature_bank.npz --participants-tsv data/cache/ds003478/participants.tsv
python scripts/06_plot_task_suite.py
```

Script 05 takes about 3 minutes on a laptop CPU.
