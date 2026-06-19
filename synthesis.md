# Synthesis — WESAD Wrist Stress Detection

> **⚠️ Provenance note (read first).** The real WESAD dataset could not be
> downloaded in the build environment (UCI's archive only ships a 261-byte
> pointer to the authors' Uni-Siegen *sciebo* share, which is JavaScript- and
> rate-limited and refuses headless download — see `download_wesad.py`).
> Every number below was produced on a **synthetic stand-in** that reproduces
> WESAD's exact pickle schema, sampling rates, and the *direction* of the
> autonomic physiology. The synthetic data is deliberately cleaner and more
> separable than real life, so the **absolute scores here are optimistic**.
> The pipeline itself is the deliverable: drop real `Sx.pkl` files into
> `data/WESAD/` and re-run — **no code changes needed**. Where it matters
> below I state what I'd expect on *real* wrist WESAD.

---

## 1. What works and what fails

**Works**
- The full pipeline runs end-to-end and is honest about its CV: **Leave-One-Subject-Out**, never a random split, so no window from a test subject ever leaks into training. This is the single most important methodological choice for wearable stress detection and the most common way published numbers get inflated.
- Feature engineering is physiologically grounded (13 features across HRV, EDA, temperature, motion), each with a one-line justification carried in the feature matrix.
- Class imbalance is handled three ways (class-weight, XGBoost sample-weight, SMOTE-inside-fold) and compared against a **majority-class baseline** so improvements are real, not just "high accuracy on an imbalanced set."
- The per-subject breakdown surfaces *who* the model fails on, which is the part that actually predicts real-world performance.

**Fails / limitations of the current run**
- On synthetic data the models are *too* good — binary macro-F1 **0.939**, 3-class **0.975**, and the RF tuning grid is completely **flat (0.939 for all six hyper-parameter settings)**. Flat grids and near-ceiling scores are a tell-tale sign of data that is too easy; real WESAD will spread those numbers out.
- The worst subject (**S7**, macro-F1 **0.419**) is a *designed-in* weak/blunted autonomic responder. The model trained on normal responders collapses on them — a genuine and important failure mode, but one I engineered rather than discovered.
- Wrist-PPG HRV (LF/HF, RMSSD) is far noisier on real hardware than in this synthetic signal; some of its apparent strength here will not survive contact with real motion artefacts.

## 2. Which signal contributed most, and the neuroscience

In this run the top binary RF importances were **LF/HF (0.217), skin temperature mean (0.199) and slope (0.161), tonic EDA / SCL (0.124), and RMSSD (0.113)** — i.e. autonomic markers dominate, motion and raw HR sit lower, exactly as physiology predicts.

The mechanism is the **autonomic nervous system**. Acute stress activates the *sympathetic* branch and withdraws *parasympathetic (vagal)* tone:
- **EDA / skin conductance** is the cleanest window into stress because eccrine sweat glands are driven **purely by sympathetic cholinergic fibres** — there is no parasympathetic counter-signal — so tonic SCL rises and phasic SCR bursts fire more often under arousal. This is why EDA "spikes" during stress.
- **HRV** (RMSSD down, LF/HF up) reflects the **sympatho-vagal balance** tipping toward sympathetic dominance; vagal withdrawal removes the high-frequency, breathing-linked variability first.
- **Peripheral skin temperature** falls because sympathetic **vasoconstriction** shunts blood away from the extremities ("cold hands under pressure").

**Honest caveat:** on *real* wrist WESAD the literature and my own expectation put **EDA/SCL as the single most informative wrist signal**, with wrist-HRV weaker than chest-ECG HRV. My synthetic generator made the HRV channel a little too clean, which is why LF/HF edged out EDA here. I would trust the *EDA-leads* story on real data over this exact ranking.

## 3. One real limitation of WESAD for real-world wearables

WESAD is a **lab study**: ~15 subjects, stress induced by a single standardised protocol (Trier Social Stress Test — public speaking + mental arithmetic), seated, in a controlled session. Real wearable stress is **free-living**: it overlaps with exercise (which raises HR, EDA *and* temperature exactly like stress), caffeine, heat, talking, and typing. A model trained only on WESAD learns "high arousal seated in a lab = stress" and will **fire constantly during a workout or a hot commute**. The dataset has almost no negative-but-high-arousal data, which is precisely the confound a shipping product must solve. Its tiny subject count also means demographic generalisation (age, skin tone affecting PPG, fitness) is essentially untested.

## 4. What I'd change to ship a per-minute stress score in NeuraEase

1. **Per-minute streaming inference.** Keep the 60 s window but slide it every 60 s (or shorter with overlap) on a ring buffer; emit a calibrated **probability**, not a hard 0/1.
2. **Calibrate and smooth.** Wrap the classifier in Platt/isotonic calibration so the score is a real probability, then apply a short temporal filter (EMA or HMM) so the UI doesn't flicker between minutes.
3. **Personal baseline normalisation.** Resting HR, HRV, SCL and skin temp vary enormously between people (the S7 failure in miniature). Standardise each feature against the *user's own* rolling baseline before inference — this is the highest-leverage change for cross-subject robustness.
4. **A motion/context gate.** Use the accelerometer (already a feature) plus phone context to suppress or flag the score during exercise and high-motion periods, directly attacking the free-living confound from §3.
5. **On-device constraints.** RandomForest/XGBoost are tiny and fast — keep them over the optional LSTM for battery and latency; quantise and run inference on-device, sync only the score.
6. **Collect labelled free-living data** (EMA "how stressed are you right now?" prompts) to fine-tune away from the lab distribution — WESAD is a *starting point*, not the deployment set.

## 5. One thing I'd do differently with more time

**Get the real WESAD data and re-run the entire pipeline unchanged**, then report the honest LOSO spread. I'd expect real wrist-only binary macro-F1 around **0.75–0.87** (not 0.94), with EDA-derived features on top and a much wider per-subject distribution. Beyond that, the single most valuable addition would be a **proper artefact-rejection / signal-quality stage** on the wrist PPG and EDA (motion-based SQI, contact-loss detection) before feature extraction — on real wrist data, signal quality, not model choice, is the dominant driver of whether stress detection works at all.
