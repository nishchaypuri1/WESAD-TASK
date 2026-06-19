"""
features.py
===========
Turn raw wrist signals into a physiologically-motivated feature matrix.

Design
------
* **Window by time, read at native rate.** Each 60 s window (50% overlap -> 30 s
  hop) is defined on the wall-clock axis. Inside it, every signal is read at its
  *own* sampling rate (BVP 64 Hz, EDA/TEMP 4 Hz, ACC 32 Hz). We never resample
  signals onto a shared grid for modelling — that would smear PPG peaks and
  invent EDA detail that the 4 Hz sensor never measured.
* **Label per window.** A window inherits the dominant WESAD study label, but
  only if that label covers >= MIN_LABEL_PURITY of the window; mixed/transition
  windows are dropped.
* **NaN, not zero, for undefined features.** If a window is too corrupt to yield
  (say) HRV, the feature is NaN and imputed downstream — zero-filling would lie.

Every feature below is accompanied by a one-sentence physiological rationale,
collected in FEATURE_JUSTIFICATIONS and exported alongside the matrix.
"""
from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.stats import linregress

from . import config as C
from .data_loading import SubjectData


# ----------------------------------------------------------------------------
# Why each feature belongs in a stress model (Step 2 requirement)
# ----------------------------------------------------------------------------
FEATURE_JUSTIFICATIONS: Dict[str, str] = {
    "hr_mean":   "Acute stress raises sympathetic drive and withdraws vagal tone, increasing mean heart rate.",
    "hr_std":    "Stress destabilises beat-to-beat rate, so short-term HR variability (std) tends to rise under load.",
    "rmssd":     "RMSSD reflects parasympathetic (vagal) activity, which is suppressed during stress, so RMSSD falls.",
    "sdnn":      "SDNN captures overall HRV; sympathetic dominance during stress compresses total variability.",
    "lf_hf":     "The LF/HF ratio proxies sympatho-vagal balance and shifts upward as stress tips the autonomic balance toward sympathetic.",
    "scl_mean":  "Sweat-gland activity is purely sympathetic, so the tonic skin-conductance level rises with stress arousal.",
    "scl_std":   "Fluctuating tonic conductance indicates an unstable arousal state characteristic of stress.",
    "scr_count": "Discrete skin-conductance responses (phasic bursts) fire more frequently when the sympathetic system is activated.",
    "scr_amp_mean": "Larger phasic SCR amplitudes signal stronger sympathetic bursts per stimulus during stress.",
    "temp_mean": "Stress triggers peripheral vasoconstriction, lowering distal skin temperature ('cold hands').",
    "temp_slope":"A downward temperature trend within a window tracks ongoing vasoconstriction as stress builds.",
    "acc_sma":   "Signal-magnitude-area quantifies gross movement, the dominant confound for wrist PPG/EDA, and must be modelled to separate motion from arousal.",
    "acc_std":   "Variability across the three accelerometer axes flags fidgeting/motion artefacts that can masquerade as physiological change.",
}
FEATURE_NAMES: List[str] = list(FEATURE_JUSTIFICATIONS.keys())


# ----------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------
def _window_bounds(duration_sec: float):
    """Yield (start_sec, end_sec) for 60 s windows with 50% overlap."""
    start = 0.0
    while start + C.WINDOW_SEC <= duration_sec + 1e-9:
        yield start, start + C.WINDOW_SEC
        start += C.STEP_SEC


def _slice(sig: np.ndarray, fs: int, t0: float, t1: float) -> np.ndarray:
    i0, i1 = int(round(t0 * fs)), int(round(t1 * fs))
    return sig[i0:min(i1, len(sig))]


def _window_label(label: np.ndarray, t0: float, t1: float) -> Optional[int]:
    """Dominant study label in the window, or None if impure / non-study."""
    seg = label[int(round(t0 * C.FS_LABEL)): int(round(t1 * C.FS_LABEL))]
    seg = seg[np.isin(seg, C.STUDY_LABELS)]
    if seg.size == 0:
        return None
    vals, counts = np.unique(seg, return_counts=True)
    dom = int(vals[np.argmax(counts)])
    purity = counts.max() / seg.size
    return dom if purity >= C.MIN_LABEL_PURITY else None


# ----------------------------------------------------------------------------
# BVP -> heart-rate / HRV features
# ----------------------------------------------------------------------------
def _bvp_ibis(bvp: np.ndarray, fs: int) -> np.ndarray:
    """Detect systolic peaks in a PPG window and return inter-beat intervals (s)."""
    if len(bvp) < fs * 5:                      # need a few seconds to be meaningful
        return np.array([])
    bvp = np.nan_to_num(bvp, nan=np.nanmean(bvp) if np.isfinite(bvp).any() else 0.0)
    # Band-pass to the cardiac band (0.5-4 Hz ~ 30-240 bpm) to kill drift & noise.
    sos = sps.butter(3, [0.5, 4.0], btype="band", fs=fs, output="sos")
    filt = sps.sosfiltfilt(sos, bvp)
    # Peaks at least 0.4 s apart (<=150 bpm), prominence from the signal scale.
    min_dist = int(0.40 * fs)
    prom = 0.5 * np.std(filt)
    peaks, _ = sps.find_peaks(filt, distance=max(min_dist, 1), prominence=max(prom, 1e-6))
    if len(peaks) < 4:
        return np.array([])
    ibi = np.diff(peaks) / fs                  # seconds
    # Physiologic plausibility gate: 0.33-2.0 s == 30-180 bpm.
    return ibi[(ibi > 0.33) & (ibi < 2.0)]


def _hrv_freq(ibi: np.ndarray) -> float:
    """LF/HF ratio from an IBI series via Welch PSD of the interpolated tachogram."""
    if len(ibi) < 6:
        return np.nan
    t = np.cumsum(ibi)
    fs_i = 4.0                                  # resample tachogram at 4 Hz
    t_even = np.arange(t[0], t[-1], 1.0 / fs_i)
    if len(t_even) < 8:
        return np.nan
    tach = np.interp(t_even, t, ibi)
    tach = tach - tach.mean()
    f, pxx = sps.welch(tach, fs=fs_i, nperseg=min(len(tach), 256))
    lf = np.trapezoid(pxx[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
    hf = np.trapezoid(pxx[(f >= 0.15) & (f < 0.40)], f[(f >= 0.15) & (f < 0.40)])
    return float(lf / hf) if hf > 0 else np.nan


def bvp_features(bvp: np.ndarray, fs: int) -> Dict[str, float]:
    ibi = _bvp_ibis(bvp, fs)
    if len(ibi) < 4:
        return dict(hr_mean=np.nan, hr_std=np.nan, rmssd=np.nan, sdnn=np.nan, lf_hf=np.nan)
    hr = 60.0 / ibi                              # instantaneous bpm
    diff_ms = np.diff(ibi) * 1000.0
    return dict(
        hr_mean=float(hr.mean()),
        hr_std=float(hr.std()),
        rmssd=float(np.sqrt(np.mean(diff_ms ** 2))),     # ms
        sdnn=float(np.std(ibi * 1000.0)),                # ms
        lf_hf=_hrv_freq(ibi),
    )


# ----------------------------------------------------------------------------
# EDA -> skin-conductance level & response features
# ----------------------------------------------------------------------------
def eda_features(eda: np.ndarray, fs: int) -> Dict[str, float]:
    if len(eda) < fs * 5:
        return dict(scl_mean=np.nan, scl_std=np.nan, scr_count=np.nan, scr_amp_mean=np.nan)
    eda = np.nan_to_num(eda, nan=np.nanmean(eda) if np.isfinite(eda).any() else 0.0)
    # Tonic SCL: very-low-pass (<0.05 Hz). Phasic SCR: band-pass 0.05-0.5 Hz, which
    # isolates the slow SCR morphology and rejects high-frequency sensor noise that
    # would otherwise be mis-counted as responses.
    sos_tonic  = sps.butter(2, 0.05, btype="low", fs=fs, output="sos")
    tonic = sps.sosfiltfilt(sos_tonic, eda)
    nyq = fs / 2.0
    hi = min(0.5, 0.9 * nyq)
    sos_phasic = sps.butter(2, [0.05, hi], btype="band", fs=fs, output="sos")
    phasic = sps.sosfiltfilt(sos_phasic, eda)
    # SCR peaks: prominence >= 0.02 microsiemens, >= 1 s apart (SCRs are slow).
    peaks, props = sps.find_peaks(phasic, prominence=0.02, distance=int(1.0 * fs))
    amps = props["prominences"] if len(peaks) else np.array([])
    return dict(
        scl_mean=float(tonic.mean()),
        scl_std=float(tonic.std()),
        scr_count=float(len(peaks)),
        scr_amp_mean=float(amps.mean()) if len(amps) else 0.0,
    )


# ----------------------------------------------------------------------------
# TEMP & ACC features
# ----------------------------------------------------------------------------
def temp_features(temp: np.ndarray, fs: int) -> Dict[str, float]:
    if len(temp) < 2:
        return dict(temp_mean=np.nan, temp_slope=np.nan)
    temp = np.nan_to_num(temp, nan=np.nanmean(temp) if np.isfinite(temp).any() else 0.0)
    t = np.arange(len(temp)) / fs
    slope = linregress(t, temp).slope            # degC per second
    return dict(temp_mean=float(temp.mean()), temp_slope=float(slope))


def acc_features(acc: np.ndarray, fs: int) -> Dict[str, float]:
    if acc.shape[0] < 2:
        return dict(acc_sma=np.nan, acc_std=np.nan)
    acc = np.nan_to_num(acc)
    # SMA = mean over time of (|x|+|y|+|z|): standard gross-activity index.
    sma = float(np.mean(np.abs(acc).sum(axis=1)))
    acc_std = float(np.mean(acc.std(axis=0)))    # mean of per-axis std
    return dict(acc_sma=sma, acc_std=acc_std)


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def extract_subject_features(sd: SubjectData) -> pd.DataFrame:
    """Full feature matrix for one subject (one row per kept window)."""
    rows = []
    dur = sd.duration_sec()
    for t0, t1 in _window_bounds(dur):
        y = _window_label(sd.label, t0, t1)
        if y is None:
            continue
        feats: Dict[str, float] = {}
        feats.update(bvp_features(_slice(sd.wrist["BVP"], sd.fs_wrist["BVP"], t0, t1),
                                  sd.fs_wrist["BVP"]))
        feats.update(eda_features(_slice(sd.wrist["EDA"], sd.fs_wrist["EDA"], t0, t1),
                                  sd.fs_wrist["EDA"]))
        feats.update(temp_features(_slice(sd.wrist["TEMP"], sd.fs_wrist["TEMP"], t0, t1),
                                   sd.fs_wrist["TEMP"]))
        i0, i1 = int(round(t0 * sd.fs_wrist["ACC"])), int(round(t1 * sd.fs_wrist["ACC"]))
        feats.update(acc_features(sd.wrist["ACC"][i0:i1], sd.fs_wrist["ACC"]))

        feats["subject"] = sd.subject
        feats["t_start"] = round(t0, 2)
        feats["label"] = y
        feats["label_name"] = C.LABELS[y]
        feats["binary"] = C.BINARY_MAP[y]        # 1 = stress, 0 = non-stress
        rows.append(feats)

    df = pd.DataFrame(rows)
    cols = ["subject", "t_start", "label", "label_name", "binary"] + FEATURE_NAMES
    return df[cols] if len(df) else df


def build_feature_matrix(subjects) -> pd.DataFrame:
    """Concatenate per-subject feature matrices into one tidy dataframe."""
    from .data_loading import load_subject
    parts = []
    for s in subjects:
        sd = load_subject(s)
        fm = extract_subject_features(sd)
        if len(fm):
            parts.append(fm)
    if not parts:
        raise RuntimeError("No windows produced — check data and label purity.")
    return pd.concat(parts, ignore_index=True)
