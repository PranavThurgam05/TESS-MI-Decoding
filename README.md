# TESS-MI-Decoding

**Can brain stimulation in one group of people help a decoder learn faster in a completely different person?**

This project looks at few-trial motor imagery (MI) EEG decoding: classifying imagined left- vs right-hand movement for a new brain–computer interface (BCI) user who has only 5–20 labelled calibration trials per class. Our method, **TESS-guided CSP**, blends spatial covariance priors from *donor* users into the new user's covariance estimate before Common Spatial Patterns (CSP) is computed. The donors are people who were trained with **transcutaneous electrical spinal stimulation (TESS)**. The new user never receives any stimulation.

---

## Key results

All numbers come from the held-out **confirmation stage**: calibrate on session 5, test on session 6, 10 non-stimulated targets, 20 random calibration draws per target. The metric is balanced accuracy (chance = 50%).

| Method (k = 5 trials/class) | Balanced accuracy |
|---|---|
| Target CSP-LDA (no prior) | 61.5% |
| Regularized target CSP-LDA | 61.6% |
| Shuffled-label TESS prior | 60.9% |
| Rest-guided CSP (non-stimulated donors) | 63.1% |
| TESS-baseline CSP (TESS donors, pre-training session) | 63.9% |
| **TESS-guided CSP (ours)** | **64.5%** |

- **vs. no prior:** +3.0 points, and 9 of 10 users improved (sign-flip p = 0.045, uncorrected).
- **Primary comparison (TESS vs. Rest donors, k = 5):** +1.4 points, 95% CI [−0.2, +3.1], 8 of 10 users improved, **p = 0.084, not significant**.
- With 20 trials per class the benefit goes away (68.1% vs 68.1%), which is what you'd expect from a prior that matters most when data are scarce.

**Bottom line:** Spatial transfer may improve decoding with limited calibration data. However, the advantage of TESS-guided transfer over Rest-guided transfer was not statistically significant, and a similar advantage existed before stimulation. The benefit specific to TESS therefore remains inconclusive.

![Statistical comparisons](results/spatial_transfer/spatial_statistical_comparisons.png)

### What didn't work (Phase 1)
Our first approach transferred information at the feature level through band-power feature weighting and classifier coefficient transfer using logistic regression. These methods produced marginal improvements over standard LR, but neither showed a consistent advantage from TESS guidance. Conventional CSP-LDA outperformed all spectral methods, motivating our shift toward spatial covariance transfer (Phase 2).

---

## Method

For each target user with *k* calibration trials per class:

1. Compute trace-normalized 8–30 Hz covariance matrices on 11 sensorimotor channels (FC5, FC1, FC2, FC6, C3, Cz, C4, CP5, CP1, CP2, CP6).
2. Shrink the class means toward the identity (0.1), then **whiten** them by the inverse square root of their average, which aligns everyone into a common reference frame.
3. Build a **donor prior** from 9 TESS-group donors' aligned class means. Each donor contributes at most 25 trials per class and session.
4. Blend: `Ã_c = (1 − λ)·A_c + λ·P_c`, with **λ = 0.75**. λ was chosen in a separate development stage using a criterion that did not favour our method.
5. Run CSP on the blended means (4 filters), compute log-variance features, and fit LDA with Ledoit–Wolf shrinkage using only the target participant's calibration data.
6. Each of the 10 Rest participants serves as the target once. Donor participant counts and trial counts are matched between groups, and all methods use identical target calibration and testing data.

**Controls:** Rest-donor prior, pre-training (session 1) TESS and Rest priors, a shuffled-label TESS prior, unregularized and regularized target-only CSP-LDA, and ERD-based logistic regression baselines. The TESS and Rest priors are always built from the same number of donors (9).

**Statistics:** results are averaged per participant first (n = 10), then compared with an exact paired sign-flip permutation test. Secondary comparisons use Holm correction.

---

## Dataset

We use the main cohort (n = 20) from the TESS–BCI study by **Alawieh et al. (2025)** ([PNAS](https://doi.org/10.1073/pnas.2418920122)).

**Dataset:** [Zenodo](https://zenodo.org/records/15454355) — download `d1_Main_Group_n20.zip`.

- 10 TESS participants (cervical spinal stimulation before each session) and 10 Rest participants
- 6 sessions each, with session 1 as a pre-conditioning baseline
- Cued left- vs right-hand MI, about 4 runs × 20 trials per session
- 32-channel EEG at 512 Hz, stored as GDF files with event codes and online probability logs

**The raw EEG is not included in this repo.** The `data/metadata/` folders hold only the manifests, trial counts, artifact logs and quality reports produced by the pipeline. [`dataset_structure.txt`](dataset_structure.txt) shows the folder layout the code expects.

---

## Repository structure

```
├── src/
│   ├── config.py                 # Paths, channels, bands, epoch window, seeds
│   ├── inspect_data.py           # Explore raw folder / GDF files
│   ├── inspect_online.py         #   "
│   ├── test_recording.py         #   "
│   ├── create_manifest.py        # Raw tree → recording manifest
│   ├── create_trials.py          # Event parsing → trial manifest, rejected trials
│   ├── preprocess.py             # Filtering, epoching
│   ├── check_preprocessing.py    # Sanity plots (PSD, example epochs)
│   ├── features.py               # 22 log band-power features
│   ├── models.py                 # Phase 1: LR, CSP-LDA, guided LR
│   ├── experiment.py             # Phase 1: calibration experiments
│   ├── analysis.py               # Phase 1: tables + figures
│   ├── transfer_models.py        # Phase 1 follow-up: feature/coefficient transfer
│   ├── transfer_experiment.py    #   develop / confirm stages
│   ├── analyze_transfer.py       #   paired statistics + figures
│   ├── spatial_prepare.py        # Phase 2: cache covariances + ERD features
│   ├── spatial_experiment.py     # Phase 2: TESS-guided CSP + all controls
│   └── plot_spatial_statistics.py# Phase 2: forest + per-participant plots
├── data/metadata/                # Phase 1 manifests & QC logs
├── results/                      # Phase 1 results + figures
│   └── spatial_transfer/         # Phase 2 (final method) results + figures
├── followup/                     # Phase 1 follow-up (sessions 3–5) data + results
├── FinalReport.pdf               # Full write-up
└── TESS_MI_Decoding_Final.pptx   # Presentation slides
```

---

## Setup

```bash
git clone https://github.com/PranavThurgam05/TESS-MI-Decoding.git
cd TESS-MI-Decoding
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The core dependencies are MNE-Python, scikit-learn, NumPy, SciPy, pandas, Matplotlib and seaborn. `requirements.txt` also pins a CUDA build of PyTorch, which the analysis doesn't need. If it fails to install, remove the `torch*` lines.

**Point the code at your data.** The raw-data path is hard-coded in two places. Edit `RAW_DIR` in `src/config.py`, and either edit `ROOT` in `src/spatial_prepare.py` or pass `--root`.

---

## Reproducing the results

Run every command from the repository root.

### Phase 2: TESS-guided CSP (final method)

```bash
# Cache covariances and ERD features for each stage
python src/spatial_prepare.py --stage develop --root /path/to/d1_Main_Group_n20
python src/spatial_prepare.py --stage confirm --root /path/to/d1_Main_Group_n20

# Development stage (selects λ), then the one-shot confirmation stage
python src/spatial_experiment.py --stage develop
python src/spatial_experiment.py --stage confirm

# Statistics figures
python src/plot_spatial_statistics.py
```

Outputs are written to `results/spatial_transfer/`. `selected_parameters.json` records the locked hyperparameters and the SHA-256 hashes of the scripts that produced them.

### Phase 1: feature-level baselines

```bash
python src/create_manifest.py
python src/create_trials.py
python src/preprocess.py
python src/features.py
python src/experiment.py
python src/analysis.py
```

### Phase 1 follow-up: feature and coefficient transfer

```bash
export TESS_FOLLOWUP=1           # Windows PowerShell: $env:TESS_FOLLOWUP="1"
python src/create_manifest.py
python src/create_trials.py
python src/preprocess.py
python src/features.py
python src/transfer_experiment.py --stage develop
python src/transfer_experiment.py --stage confirm
python src/analyze_transfer.py
```

Outputs are written to `followup/results/`.

---

## Acknowledgements

The data come from Alawieh et al., *TESS–BCI study* (PNAS 2025). Regularized and composite CSP (Lotte & Guan; Kang et al.) and Euclidean alignment (He & Wu) are the methods our covariance transfer is closest to.
=======

## Project Demonstration Notebook

`project.ipynb` compares target-only, regularized, Rest-guided and TESS-guided CSP-LDA on one real held-out target participant, and displays the saved aggregate results. `project.html` contains its executed outputs. `demo/sample_data.npz` contains the small derived EEG covariance sample and donor priors (see `demo/README.md` for attribution). The notebook does not require raw EEG, a GPU or full experiment execution.

From the repository root, install `requirements-demo.txt` and open `project.ipynb` in Jupyter or VS Code.

