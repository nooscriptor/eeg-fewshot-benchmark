# Few-shot clinical EEG: `universal-brain` vs. classical bandpower

We test whether frozen features from Meta's `universal-brain` model (85M parameters) separate people with high and low depression scores better than classical EEG bandpower, when only 15 to 80 subjects are available for training. The code is a reusable scaffold: to run the same comparison on a private clinical cohort, you add a dataset loader and a config file.

## Key findings

- **No clear winner.** With 80 training subjects, `universal-brain` reaches an AUROC of 0.756 and bandpower 0.689, but the gap is not statistically significant (p = 0.11).
- **Five numbers do about as well.** Average power in five frequency bands over the whole scalp scores 0.720 on the full cohort, against 0.754 for `universal-brain` (p = 0.42).
- **Recruitment order predicts the groups better than any EEG model.** Subject number alone reaches 0.923, because controls were mostly recorded first and high-score subjects last.
- **Lower alpha power is probably not a depression marker here.** It appears when the two groups were recorded in different periods and vanishes when they were recorded in the same one.

## Results by training size

![AUROC by number of training subjects, with bands showing 1 SD across splits](results/ds003478/learning_curve_auroc.png)

| Train N | Universal Brain AUROC | Classic PSD AUROC | Delta | Win rate |
|---:|---:|---:|---:|---:|
| 15 | 0.654 | 0.639 | +0.015 | 60% |
| 30 | 0.688 | 0.652 | +0.036 | 62% |
| 50 | 0.694 | 0.657 | +0.037 | 68% |
| 80 | 0.756 | 0.689 | +0.067 | 82% |

Values are means over 50 subject-wise splits. Win rate is the share of splits where `universal-brain` scored higher.

## Confounding audit

The first 50 subjects were all controls and the last 27 all had high depression scores. Only the 44 in between were recruited over the same period. We compared the models on everyone, within those 44, and after training on the other 77. "No EEG" uses only subject number, age, sex and recording length.

| AUROC (0.5 = chance) | No EEG | 5 band averages | Classic PSD | Universal Brain |
|---|---:|---:|---:|---:|
| All 121 subjects | 0.914 | 0.720 | 0.708 | 0.754 |
| Same period (44) | 0.454 | 0.713 | 0.696 | 0.598 |
| Train on the other 77, test on the 44 | 0.480 | 0.638 | 0.613 | 0.684 |

- **All subjects:** these scores cannot be read as depression detection, since a model without EEG does better.
- **Same period:** the simple features look better, but each split has about 35 training and 9 test subjects. The gaps are not significant.
- **Unseen period:** `universal-brain` leads, but a different classifier (kNN) reverses the order: 0.594 against 0.702 for the five bands. EEG models score above the no-EEG model, which hints at a modest real signal, but this is not significant either.

![Left: AUROC by task with 95% intervals. Right: band power differences by recording period](results/ds003478/task_suite/task_suite.png)

Alpha and delta also change between early and late recordings among controls alone. Theta and beta differ between groups even within the same period, which is worth testing in a new cohort.

**What this means:** a foundation model should first beat five band averages, and random subject-wise cross-validation does not protect against recruitment bias. Choosing between these models needs a cohort where both groups are recruited over the same period.

## How it works

- **Data:** 121 subjects from OpenNeuro `ds003478`, 62 EEG channels, cut into the same 8-second windows for both branches. High score means BDI ≥ 13; controls have BDI ≤ 7.
- **Branch A:** frozen `universal-brain` features with a linear classifier.
- **Branch B:** Welch power in five frequency bands per channel, with the same linear classifier.
- **Validation:** 5-fold cross-validation repeated 10 times, split by subject. Scaling and regularization are fitted inside the training fold only.

Preprocessing, statistics and full results are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Quick start

Requires Python 3.12+; a GPU is recommended.

```bash
pip install -e .
pip install git+https://github.com/facebookresearch/universal-brain
python scripts/03_run_benchmark.py
```

To run on Kaggle instead, use [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb) (about 45 minutes on a T4).

```text
eeg-fewshot-benchmark/
├── configs/          # Experiment settings
├── docs/             # Methodology
├── notebooks/        # Kaggle runner
├── results/          # Result tables and plots
├── scripts/          # Inspection, benchmark, confounding audit, model comparisons
├── src/eeg_bench/    # Data loading, features, evaluation
└── tests/            # Leakage, preprocessing and metric tests
```
