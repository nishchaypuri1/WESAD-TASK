"""
data_loading.py
===============
Load WESAD per-subject pickles, build a physical time axis for each signal, and
audit data quality.

WESAD .pkl schema (identical for the real dataset and our synthetic stand-in)::

    {
      'subject': 'S2',
      'signal': {
        'chest': {'ACC','ECG','EMG','EDA','Temp','Resp'},   # all 700 Hz
        'wrist': {'ACC' (n,3), 'BVP' (n,1), 'EDA' (n,1), 'TEMP' (n,1)}
      },
      'label': np.ndarray, shape (N,), 700 Hz, int codes 0-7
    }

This pipeline is **wrist-first**: a real consumer wearable (the NeuraEase use
case) only has an E4-class wrist device, so we deliberately model the wrist
signals and treat the chest RespiBAN as unavailable at deployment. The loader
still *exposes* the chest dict if present, but the feature layer ignores it.
"""
from __future__ import annotations
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from . import config as C


# ----------------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------------
@dataclass
class SubjectData:
    """Everything the rest of the pipeline needs about one subject."""
    subject: str
    wrist: Dict[str, np.ndarray]          # 'BVP','EDA','TEMP' -> (n,), 'ACC' -> (n,3)
    label: np.ndarray                     # (N,) at 700 Hz
    fs_label: int = C.FS_LABEL
    fs_wrist: Dict[str, int] = field(default_factory=lambda: dict(C.FS_WRIST))

    def duration_sec(self) -> float:
        return len(self.label) / self.fs_label


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def real_data_available() -> bool:
    """True if at least one real/synthetic Sx/Sx.pkl exists under data/WESAD."""
    return any((C.DATA_DIR / s / f"{s}.pkl").exists() for s in C.ALL_SUBJECTS)


def _squeeze(x) -> np.ndarray:
    """Coerce a WESAD signal array to (n,) for 1-D channels, (n,3) for ACC."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    return arr


def load_subject(subject: str, data_dir: Path | None = None) -> SubjectData:
    """Load one subject pickle. Works on the real WESAD release unchanged.

    WESAD pickles were written under Python 2, so they must be unpickled with
    ``encoding='latin1'``; we fall back to the default encoding for our own
    (Python-3-written) synthetic files.
    """
    data_dir = data_dir or C.DATA_DIR
    path = data_dir / subject / f"{subject}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No pickle for {subject} at {path}")

    with open(path, "rb") as fh:
        try:
            data = pickle.load(fh, encoding="latin1")   # real WESAD (py2 pickle)
        except (UnicodeDecodeError, TypeError):
            fh.seek(0)
            data = pickle.load(fh)                       # synthetic (py3 pickle)

    wrist_raw = data["signal"]["wrist"]
    wrist = {
        "BVP":  _squeeze(wrist_raw["BVP"]),
        "EDA":  _squeeze(wrist_raw["EDA"]),
        "TEMP": _squeeze(wrist_raw["TEMP"]),
        "ACC":  np.asarray(wrist_raw["ACC"], dtype=np.float64),  # keep (n,3)
    }
    label = _squeeze(data["label"]).astype(int)
    return SubjectData(subject=str(data.get("subject", subject)),
                       wrist=wrist, label=label)


# ----------------------------------------------------------------------------
# Time axes & alignment
# ----------------------------------------------------------------------------
def time_axis(n_samples: int, fs: int) -> np.ndarray:
    """Seconds-from-start axis for a signal of length ``n_samples`` at ``fs`` Hz."""
    return np.arange(n_samples) / float(fs)


def label_at(sd: SubjectData, t_sec: np.ndarray) -> np.ndarray:
    """Nearest-sample label lookup at arbitrary times (used to colour plots)."""
    idx = np.clip((t_sec * sd.fs_label).astype(int), 0, len(sd.label) - 1)
    return sd.label[idx]


def resample_to_common_grid(sd: SubjectData, target_fs: int = 4) -> pd.DataFrame:
    """Resample all wrist signals onto ONE shared time grid for visualisation.

    We use a rational (polyphase) resample rather than naive slicing so the
    decimated BVP/ACC keep their morphology. The common grid is anchored to the
    label axis so every column is time-aligned. This frame is for *plotting and
    EDA only* — the feature layer never resamples (it windows by time and reads
    each signal at its native rate, which avoids resampling artefacts).
    """
    dur = sd.duration_sec()
    n_target = int(dur * target_fs)
    t = np.arange(n_target) / target_fs
    out = {"t_sec": t, "label": label_at(sd, t)}

    for name in ("BVP", "EDA", "TEMP"):
        sig = sd.wrist[name]
        rs = resample_poly(sig, up=target_fs, down=sd.fs_wrist[name])
        out[name] = _fit_length(rs, n_target)

    acc = sd.wrist["ACC"]
    acc_mag = np.sqrt((acc ** 2).sum(axis=1))             # vector magnitude
    rs = resample_poly(acc_mag, up=target_fs, down=sd.fs_wrist["ACC"])
    out["ACC_mag"] = _fit_length(rs, n_target)
    return pd.DataFrame(out)


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Pad/trim a resampled vector to exactly n samples."""
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - len(x), x[-1] if len(x) else 0.0)])


# ----------------------------------------------------------------------------
# Class distribution & data quality
# ----------------------------------------------------------------------------
def class_distribution(sd: SubjectData) -> pd.Series:
    """Seconds spent in each *study* condition (1-4) for this subject."""
    counts = pd.Series(sd.label).value_counts().sort_index()
    secs = counts / sd.fs_label
    secs.index = [C.LABELS.get(int(i), str(i)) for i in secs.index]
    return secs[[C.LABELS[c] for c in C.STUDY_LABELS if C.LABELS[c] in secs.index]]


def data_quality_report(sd: SubjectData) -> Dict[str, dict]:
    """Per-signal quality checks: NaNs, flatlines, saturation, and plausibility.

    These are the failure modes that actually bite wrist PPG/EDA in the wild:
      * NaN / inf            -> sensor dropout or packet loss
      * flatline runs        -> device not in contact / disconnected
      * EDA == 0             -> electrode lost skin contact (classic E4 artefact)
      * TEMP out of [20,42]  -> device off-wrist
    """
    report: Dict[str, dict] = {}
    for name in ("BVP", "EDA", "TEMP"):
        sig = sd.wrist[name]
        n = len(sig)
        finite = np.isfinite(sig)
        d = {
            "n_samples": int(n),
            "pct_nan_or_inf": round(100 * (1 - finite.mean()), 4),
            "pct_flatline": round(100 * _flatline_fraction(sig), 4),
            "min": float(np.nanmin(sig)) if n else float("nan"),
            "max": float(np.nanmax(sig)) if n else float("nan"),
        }
        if name == "EDA":
            d["pct_zero_eda"] = round(100 * float(np.mean(sig <= 0)), 4)
        if name == "TEMP":
            d["pct_temp_off_wrist"] = round(
                100 * float(np.mean((sig < 20) | (sig > 42))), 4)
        report[name] = d

    acc = sd.wrist["ACC"]
    mag = np.sqrt((acc ** 2).sum(axis=1))
    report["ACC"] = {
        "n_samples": int(len(acc)),
        "pct_nan_or_inf": round(100 * (1 - np.isfinite(mag).mean()), 4),
        # Sustained high magnitude => motion artefact contaminating BVP/EDA.
        "pct_high_motion": round(100 * float(np.mean(mag > _motion_thresh(mag))), 4),
    }
    return report


def _flatline_fraction(sig: np.ndarray, eps: float = 1e-9) -> float:
    if len(sig) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(sig)) < eps))


def _motion_thresh(mag: np.ndarray) -> float:
    """Robust motion threshold: median + 3*MAD (in g, ACC already ~g units)."""
    med = np.median(mag)
    mad = np.median(np.abs(mag - med)) + 1e-9
    return med + 3 * 1.4826 * mad
