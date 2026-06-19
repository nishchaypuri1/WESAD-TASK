# WESAD Wrist-Based Stress Detection

A complete, runnable, GitHub-ready ML pipeline that detects **stress vs.
non-stress** (and, as a stretch, **baseline / stress / amusement**) from
**wrist** wearable signals (Empatica E4: BVP, EDA, TEMP, ACC), using the
WESAD dataset schema, **Leave-One-Subject-Out** cross-validation, and an
honest model comparison.

---

## ⚠️ READ THIS FIRST — data provenance

**The numbers in this repo were produced on SYNTHETIC data, not real WESAD.**

The real WESAD dataset could not be downloaded in the build environment. UCI's
official archive (dataset 465) ships only a **261-byte pointer file** linking to
the authors' University of Siegen *sciebo* share. That share is JavaScript-gated
and rate/limit-protected and refuses headless (`curl`/`wget`) download — it
returns the HTML landing page instead of the ~2.1 GB zip. The full
investigation and a best-effort fetcher are in **`download_wesad.py`**.

So this repo takes the honest path the brief itself allows:

> Build the **complete real pipeline** and validate it end-to-end on a
> **synthetic stand-in** that reproduces WESAD's *exact* pickle schema,
> sampling rates, and the *direction* of the autonomic physiology.

**What this means for you**
- ✅ The pipeline is real, runs end-to-end, and is the actual deliverable.
- ✅ It runs **unchanged** on real WESAD `.pkl` files — just drop them in (below).
- ⚠️ The synthetic data is cleaner and more separable than reality, so the
  scores here (binary macro-F1 **0.939**) are **optimistic**. On real wrist
  WESAD I'd expect binary LOSO macro-F1 ≈ **0.75–0.87**.
- ⚠️ Feature-importance *ranking* is broadly right (autonomic markers lead) but
  on real wrist data **EDA/SCL** typically leads; here the synthetic HRV channel
  is a touch too clean. See `synthesis.md` for the honest discussion.

---

## Quickstart (synthetic — works out of the box)

```bash
pip install -r requirements.txt

# 1) generate the synthetic WESAD stand-in (exact schema + sampling rates)
python -m src.make_synthetic_wesad --subjects 6

# 2) run Steps 1-4 end-to-end; writes everything to outputs/
python run_pipeline.py

# 3) (optional) open the narrated notebook
jupyter lab notebooks/wesad_pipeline.ipynb
```

## Run on REAL WESAD instead

1. Download `WESAD.zip` (~2.1 GB) from the dataset page:
   <https://archive.ics.uci.edu/dataset/465/wesad> (follow the link inside to
   the authors' share), or see `download_wesad.py` for the direct instructions.
2. Unzip so the layout is `data/WESAD/S2/S2.pkl`, `data/WESAD/S3/S3.pkl`, …
3. `python run_pipeline.py` — the loader auto-detects real subjects (S2–S17,
   excluding S1/S12 per the dataset) and **everything runs unchanged**.

The real WESAD pickles are read with `latin1` encoding; the schema this repo
expects is exactly `{subject, signal:{chest:{ECG,Resp,ACC}, wrist:{BVP,EDA,
TEMP,ACC}}, label}`.

---

## Repository layout

```
wesad-stress-detection/
├── README.md               ← you are here
├── synthesis.md            ← Step 5 write-up (what works/fails, neuroscience, deployment)
├── requirements.txt
├── run_pipeline.py         ← headless Steps 1-4 orchestrator → outputs/
├── download_wesad.py       ← best-effort real-data fetcher + manual instructions
├── data/WESAD/             ← Sx/Sx.pkl live here (synthetic or real)
├── notebooks/
│   └── wesad_pipeline.ipynb← narrated Steps 1-4 with inline figures
├── src/
│   ├── config.py           ← paths, sampling rates, label maps, window params
│   ├── data_loading.py     ← load, align, class distribution, data-quality report
│   ├── features.py         ← 60s/50%-overlap windows → 13 features + justifications
│   ├── make_synthetic_wesad.py ← synthetic generator (exact WESAD schema)
│   ├── models.py           ← baseline/RF/XGB/SMOTE-RF, LOSO CV, RF tuning
│   └── evaluate.py         ← confusion, per-subject, importances, signal plots
└── outputs/                ← all generated CSVs, tables, and figures
```

## Method summary

- **Signals (wrist / Empatica E4):** BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz, ACC 32 Hz.
  Chest RespiBAN (700 Hz) is present in the schema but intentionally ignored —
  wrist-only is both memory-light and the correct *deployment* target for a
  consumer wearable.
- **Windows:** 60 s, 50 % overlap (30 s step). A window keeps a label only if
  ≥ 80 % of its samples share one study condition, else it is dropped.
- **13 features** with one-sentence physiological justifications (see
  `outputs/feature_justifications.csv`):
  - *HRV (from BVP):* `hr_mean`, `hr_std`, `rmssd`, `sdnn`, `lf_hf`
  - *EDA:* `scl_mean`, `scl_std`, `scr_count`, `scr_amp_mean`
  - *Temp:* `temp_mean`, `temp_slope`
  - *Motion:* `acc_sma`, `acc_std`
- **Models:** majority baseline → RandomForest (LOSO-tuned) → XGBoost →
  SMOTE+RandomForest. Imbalance handled via class-weight / sample-weight / SMOTE
  (SMOTE applied *inside* each training fold only).
- **Validation:** **Leave-One-Subject-Out** — the only honest CV for this task.

---

## Results (SYNTHETIC data, 6 subjects S2–S7 — optimistic, see banner)

### Binary — stress vs non-stress (LOSO)

| model               | macro-F1 | accuracy | precision | recall |
|---------------------|:--------:|:--------:|:---------:|:------:|
| majority_baseline   |  0.419   |  0.722   |   0.361   | 0.500  |
| random_forest       | **0.939**|  0.954   |   0.970   | 0.917  |
| xgboost             |  0.939   |  0.954   |   0.970   | 0.917  |
| smote_random_forest |  0.939   |  0.954   |   0.970   | 0.917  |

Per-class: non-stress P0.94 / R1.00 / F0.97 (n=156); stress P1.00 / R0.83 / F0.91 (n=60).

### 3-class — baseline / stress / amusement (LOSO)

| model             | macro-F1 | accuracy |
|-------------------|:--------:|:--------:|
| majority_baseline |  0.193   |  0.407   |
| random_forest     | **0.975**|  0.975   |
| xgboost           |  0.960   |  0.963   |

### Per-subject (binary, RandomForest)

`S2–S6 = 1.000`, **worst = S7 = 0.419**. S7 is a *deliberately* blunted
autonomic responder: a model trained on normal responders fails on an atypical
one — the key cross-subject generalisation lesson, in miniature.

### Top binary feature importances (RandomForest)

`lf_hf 0.217 · temp_mean 0.199 · temp_slope 0.161 · scl_mean 0.124 · rmssd 0.113`
→ autonomic markers dominate, motion/raw-HR sit lower, as physiology predicts.

Figures (in `outputs/`): `step1_signals_by_state.png`,
`step4_confusion_binary.png`, `step4_per_subject_binary.png`,
`step4_feature_importances.png`, `step4_confusion_3class.png`.

---

## Honest caveats

- Flat RF tuning grid (0.939 for all settings) + near-ceiling scores = the
  synthetic data is *too easy*. Real WESAD will spread these out.
- Wrist-PPG HRV is much noisier on real hardware than modelled here.
- WESAD is a small (~15-subject) **lab** study; free-living confounds
  (exercise, heat, caffeine) are its biggest real-world limitation. See
  `synthesis.md` §3–4.
