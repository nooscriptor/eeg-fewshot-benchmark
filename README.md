# Few-Shot Clinical HD-EEG Benchmark (`universal-brain` vs Classical Spectral Baseline)

A modular, leakage-free benchmark comparing frozen foundation-model representations
(**Meta FAIR `facebookresearch/universal-brain` Base, 85M params**) against a standard clinical
resting-state EEG baseline (**Welch log-relative bandpower** across $\delta, \theta, \alpha, \beta, \gamma$)
in low-sample clinical regimes ($N = 15, 30, 50, 80$ training subjects), paired with a
**quantitative recruitment-order confounding audit** on OpenNeuro `ds003478`.

Built as a **dataset-agnostic clinical scaffold**: swapping only the `DatasetAdapter` subclass in
[src/eeg_bench/data.py](src/eeg_bench/data.py) runs the identical channel hygiene, streaming
feature extraction, and subject-wise evaluation protocol on private clinical HD-EEG cohorts.

---

## 1. Few-Shot Benchmark Results on OpenNeuro `ds003478` ($N = 121$ Subjects, 10,288 Windows)

![Few-Shot Learning Curve](results/ds003478/learning_curve_auroc.png)

### Primary Evaluation — Mean Subject Pooling (50 paired subject-wise splits: 5-fold × 10 repeats)

*Note on metrics & Nadeau–Bengio correction:* $p_{\text{NB}}$ uses the exact subsampled
test-to-train ratio $n_{\text{test}} / n_{\text{train}} = 24.2 / N$ (not the full-fold ratio
$24.2 / 96.8$). **AUROC** is the primary threshold-free metric; `Bal. Acc.` uses a fixed `0.50`
probability cutoff on uncalibrated L2 posteriors (which shrink toward the `0.380` positive base
rate under strong regularization at low $N$), and chance **PR-AUC** equals the `0.380` prevalence.

| Train Subjects ($N$) | $n_{\text{test}}/n_{\text{train}}$ | Universal Brain AUROC | Classic PSD AUROC | $\Delta$ AUROC (UB − Classic) | Win Rate (UB > Classic) | Nadeau–Bengio $p_{\text{NB}}$ | UB Bal. Acc. | Classic Bal. Acc. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **15** | `1.613` | `0.654 ± 0.134` | `0.639 ± 0.128` | `+0.015 ± 0.130` | `60%` (30/50) | `0.927` | `0.557` | `0.535` |
| **30** | `0.807` | `0.688 ± 0.106` | `0.652 ± 0.137` | `+0.036 ± 0.132` | `62%` (31/50) | `0.763` | `0.579` | `0.534` |
| **50** | `0.484` | `0.694 ± 0.117` | `0.657 ± 0.118` | `+0.037 ± 0.107` | `68%` (34/50) | `0.628` | `0.614` | `0.551` |
| **80** | `0.303` | **`0.756 ± 0.107`** | `0.689 ± 0.108` | **`+0.067 ± 0.073`** | **`82%` (41/50)** | `0.111` | **`0.684`** | `0.576` |

### Sensitivity Analysis — Median Subject Pooling

| Train Subjects ($N$) | Universal Brain AUROC | Classic PSD AUROC | $\Delta$ AUROC (UB − Classic) | Win Rate (UB > Classic) | Nadeau–Bengio $p_{\text{NB}}$ |
|---:|---:|---:|---:|---:|---:|
| **15** | `0.644 ± 0.128` | `0.633 ± 0.126` | `+0.011 ± 0.124` | `54%` (27/50) | `0.944` |
| **30** | `0.670 ± 0.114` | `0.643 ± 0.128` | `+0.027 ± 0.139` | `52%` (26/50) | `0.829` |
| **50** | `0.680 ± 0.120` | `0.662 ± 0.113` | `+0.018 ± 0.115` | `52%` (26/50) | `0.829` |
| **80** | **`0.744 ± 0.107`** | `0.684 ± 0.108` | **`+0.061 ± 0.081`** | **`74%` (37/50)** | `0.195` |

---

## 2. Critical Finding: Recruitment-Order Confounding Audit ([scripts/04_audit_confounding.py](scripts/04_audit_confounding.py))

In `ds003478`, recruitment order (`Original_ID` `507..628`) is strongly confounded with BDI group:
- The **first 50 valid subjects** (`Original_ID` `507..557`) are **100% controls** (`BDI <= 7`).
- The **last 27 valid subjects** (`Original_ID` `602..628`) are **100% high-BDI** (`BDI >= 13`).
- **`Original_ID` alone predicts `BDI >= 13` with `AUROC = 0.923`** across the 121 subjects, outperforming any EEG model.
- Only **44 subjects** (`Original_ID` `558..601`: 19 high-BDI, 25 controls) fall in the concurrent recruitment overlap window where `AUROC(Original_ID) = 0.440`.

To test whether EEG models exploit recording-period drift (*shortcut learning*) rather than depressive physiology, we ran three targeted experiments on the full $N=121$ feature bank ([results/ds003478/confounding_audit.csv](results/ds003478/confounding_audit.csv)):

| Confounding Experiment (5×10 RepeatedStratifiedKFold) | $N$ | Universal Brain AUROC | Classic PSD AUROC | Interpretation |
|---|---:|---:|---:|---|
| **A. Period drift within Controls ONLY** (`BDI <= 7`, `ID > 545` vs `<= 545`) | `75` | **`0.729 ± 0.143`** ($p_{\text{NB}} = 0.0034$) | `0.644 ± 0.146` ($p_{\text{NB}} = 0.063$) | Frozen `universal-brain` significantly decodes early vs late recording batch among healthy controls (whereas within the 46 high-BDI subjects in `558..628`, period AUROC is `0.504`, chance — localizing the shift between the early `<558` control wave and the `>=558` wave). |
| **B. Train & test strictly inside concurrent window** (`ID 558..601`, `AUROC(ID) = 0.440`) | `44` | `0.598 ± 0.226` | **`0.696 ± 0.202`** | At `N_train ~ 35` (comparable to the `N = 30` learning-curve point, where full-cohort UB got `0.688` vs Classic `0.652`), removing the non-overlapping temporal tails leaves Classical Welch PSD intact (`0.696`) while `universal-brain` drops (`0.598`). |
| **C. Full-cohort train (`N_train ~ 97`), scored only on held-out concurrent subjects** | `121 -> 44` | `0.698 ± 0.229` | `0.658 ± 0.182` | Roughly `+0.058` of `universal-brain`'s `0.756` full-cohort AUROC comes from easier classification of the non-overlapping early-control / late-case tails. |

### Methodological Takeaways

1. **Higher-capacity foundation embeddings are more sensitive to acquisition drift:** Because
   `universal-brain` encodes broadband (`0.1–75 Hz`) 768-dimensional representations rather than 5
   coarse relative power ratios, it picks up subtle session/hardware/period drift across `Original_ID`
   (`AUROC = 0.729` among healthy controls, $p_{\text{NB}} = 0.0034$). On datasets with sequential
   group recruitment like `ds003478`, random subject-wise CV does **not** eliminate temporal shortcut
   learning.
2. **Statistical conservatism matters:** Using the exact few-shot $n_{\text{test}}/n_{\text{train}}$
   ratio in Nadeau & Bengio's (2003) resampled paired t-test yields $p_{\text{NB}} = 0.111$ at $N=80$
   (despite an 82% split win rate), reflecting the ~24-subject held-out fold size.
3. **No unverified mechanistic claims:** This benchmark tests frozen linear probing (`768` dims,
   `0.1–75 Hz`) against 5-band relative Welch PSD (`310` dims, `1–45 Hz`). Separating finer spectral
   shape ($1/f$ slope, peak alpha frequency, 45–75 Hz power) from genuine cross-channel phase/temporal
   structure requires dedicated phase-randomization or spectral-residualization ablations.
4. **Pretraining corpus check:** Direct inspection of the installed `universal_brain/configs/eeg.yaml`
   pretraining configuration confirms that `ds003478` is **not** listed among the EEG pretraining
   studies (NeuralBench evaluation datasets are held out in Meta's pipeline). Nevertheless, evaluating
   on chronologically balanced, private clinical cohorts remains essential to eliminate acquisition-order
   confounding.

---

## 3. Experimental Design & Anti-Leakage Protocol

- **Shared Channel Hygiene & Window Alignment ([src/eeg_bench/preprocessing.py](src/eeg_bench/preprocessing.py)):**
  - Excludes `sub-038` (`INVALID PARTICIPANT`, `BDI = NaN`) → **121 valid subjects** (46 `BDI >= 13`,
    75 `BDI <= 7`, 0 in `8..12`), aggregating all available resting-state runs (**10,288** 8.0 s windows).
  - Drops `HEOG`, `VEOG`, and `EKG` (present in 71/121 subjects and stored with type `eeg` in the
    raw `.set` files, which would otherwise contaminate scalp channels via Common Average Reference)
    plus `CB1`/`CB2` (missing `n/a` coordinates in `*_electrodes.tsv`), leaving **62 clean 10-05 EEG
    channels** (60 scalp electrodes + `M1`/`M2` mastoids; excluding `M1`/`M2` changes classical PSD
    AUROC by `< 0.002` at $N=80$) in deterministic sorted order with canonical MNE `colin27_1005`
    coordinates.
  - Both branches evaluate the **exact same non-overlapping 8.0 s windows**.
- **Branch A — Foundation Model Linear Probing ([src/eeg_bench/features_ub.py](src/eeg_bench/features_ub.py)):**
  - Frozen `facebookresearch/universal-brain` (`base`, ViT-B 85M encoder, `device="eeg"`), using
    Meta's `eeg_200hz` preset (`0.1–75 Hz`, 50/60 Hz harmonic notch, 200 Hz, per-channel
    `RobustScaler` clamped at ±20, retaining the recording's native online reference `Between Cz & CPz`
    as in pretraining) and instantiating a fresh `Processor` per subject to prevent `neuralset`'s
    `keep_in_ram=True` memory accumulation.
- **Branch B — Classical Spectral Baseline ([src/eeg_bench/features_classic.py](src/eeg_bench/features_classic.py)):**
  - 60 Hz harmonic notch → 0.5–45 Hz bandpass → 200 Hz resample → Common Average Reference → Welch
    PSD (`nperseg = 400`, 0.5 Hz res.) → $\log_{10}$ relative power in $\delta, \theta, \alpha, \beta, \gamma$ (`310` dims).
- **Anti-Leakage Validation ([src/eeg_bench/eval_fewshot.py](src/eeg_bench/eval_fewshot.py), [tests/test_leakage.py](tests/test_leakage.py)):**
  - Strictly **subject-wise** `RepeatedStratifiedKFold` (5×10); few-shot subsampling strictly inside
    the training fold; nested `GridSearchCV(Pipeline([StandardScaler, LogisticRegression]))`; verified
    on null Gaussian noise ($p = 768 \gg N = 121 \implies \text{AUROC} \approx 0.50$).

---

## Repository Structure

```text
eeg-fewshot-bench/
├── configs/ds003478.yaml          # Experiment parameters (bands, channels, few-shot grid)
├── results/ds003478/              # Benchmark CSVs, confounding_audit.csv, & 300-DPI plot
├── src/eeg_bench/
│   ├── data.py                    # Abstract DatasetAdapter + streaming S3 OpenNeuro loader
│   ├── preprocessing.py           # Channel hygiene, canonical montage, shared 8s windows
│   ├── features_classic.py        # Branch B: Welch log-relative bandpower (310 dims)
│   ├── features_ub.py             # Branch A: Frozen Universal Brain extractor (768 dims)
│   ├── pipeline.py                # Resume-safe subject-by-subject streaming orchestrator
│   └── eval_fewshot.py            # Subject-wise few-shot CV, exact Nadeau-Bengio test, plot
├── scripts/
│   ├── 01_inspect_ds003478.py     # Metadata inspection & 0-MB S3 run audit (--audit-runs)
│   ├── 02_test_universal_brain.py # Universal Brain API & VRAM smoke test
│   ├── 03_run_benchmark.py        # Full streaming extraction + evaluation CLI
│   └── 04_audit_confounding.py    # Quantitative recruitment-order (Original_ID) audit
├── notebooks/
│   └── kaggle_runner.ipynb        # Autonomous Kaggle T4 notebook (auto Python 3.12 via uv)
└── tests/
    └── test_leakage.py            # Anti-leakage, Nadeau-Bengio ratio, & preprocessing tests
```

## Reproducing Locally or on Kaggle

- **Kaggle (Full 121-subject T4 GPU run, ~40–50 min):** Upload
  [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb), enable **GPU T4 x2** and
  **Internet: On**, set `REPO_URL` in Cell 1, and run **Save & Run All (Commit)**.
- **Local tests & confounding audit:**
  ```bash
  uv venv && source .venv/bin/activate
  uv pip install -e ".[dev]"
  pytest -v
  python scripts/04_audit_confounding.py
  ```
