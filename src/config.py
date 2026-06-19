"""
config.py
=========
Single source of truth for the WESAD stress-detection pipeline.

Everything that another module might need to *agree on* lives here: filesystem
layout, the (fixed, hardware-defined) Empatica E4 sampling rates, the WESAD
label codes, and the windowing parameters. Nothing here loads data or does
computation — it is pure configuration so the rest of the codebase stays
deterministic and easy to audit.
"""
from __future__ import annotations
from pathlib import Path

# ----------------------------------------------------------------------------
# Filesystem layout
# ----------------------------------------------------------------------------
# Resolve relative to this file so the pipeline runs from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR     = PROJECT_ROOT / "data" / "WESAD"   # expects data/WESAD/S2/S2.pkl, ...
OUTPUT_DIR   = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Sampling rates (Hz)
# ----------------------------------------------------------------------------
# These are *hardware* constants for the wrist Empatica E4 and chest RespiBAN,
# exactly as documented in the WESAD readme. They are NOT inferred from the
# data — the .pkl files do not store timestamps, only raw sample arrays, so the
# only way to build a time axis is to divide sample index by the known rate.
FS_WRIST = {
    "BVP":  64,   # blood volume pulse  (photoplethysmography)
    "EDA":   4,   # electrodermal activity
    "TEMP":  4,   # skin temperature
    "ACC":  32,   # 3-axis accelerometer
}
FS_CHEST = 700    # every RespiBAN channel (ECG/EMG/EDA/Temp/Resp/ACC) is 700 Hz
FS_LABEL = 700    # the label channel is sampled with the chest device

# ----------------------------------------------------------------------------
# WESAD label codes (from the dataset readme)
# ----------------------------------------------------------------------------
# 0 = transient / not defined, 5/6/7 = should be ignored per the protocol.
# The four study conditions we care about are 1-4.
LABELS = {
    0: "transient",
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
    5: "ignore",
    6: "ignore",
    7: "ignore",
}
STUDY_LABELS = [1, 2, 3, 4]          # the only codes we keep
STRESS_CODE  = 2

# Task definitions ----------------------------------------------------------
# Binary is the primary target; 3-class is the stretch goal. Both are derived
# from the same windowed label so we never re-window.
BINARY_MAP = {                       # 1 = stress, 0 = non-stress
    1: 0,   # baseline    -> non-stress
    2: 1,   # stress      -> stress
    3: 0,   # amusement   -> non-stress
    4: 0,   # meditation  -> non-stress
}
THREE_CLASS_CODES = [1, 2, 3]        # baseline / stress / amusement
THREE_CLASS_NAMES = {1: "baseline", 2: "stress", 3: "amusement"}

# ----------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------
WINDOW_SEC  = 60.0     # 60-second analysis window (long enough for HRV + LF/HF)
OVERLAP     = 0.50     # 50% overlap between consecutive windows
STEP_SEC    = WINDOW_SEC * (1.0 - OVERLAP)   # => 30 s hop
# A window's label is the dominant study label inside it; windows that are not
# at least this "pure" are dropped to avoid teaching the model on transitions.
MIN_LABEL_PURITY = 0.80

# Subjects shipped by WESAD (note: there is no S1 or S12 in the release).
ALL_SUBJECTS = [f"S{i}" for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17)]

RANDOM_STATE = 42
