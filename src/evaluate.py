"""
evaluate.py
===========
Honest reporting for Step 4: per-class precision/recall/F1, confusion matrix,
per-subject LOSO scores (with the best/worst gap made explicit), and the
RandomForest top-10 feature importances with a physiological read.
"""
from __future__ import annotations
from typing import Dict

import matplotlib
matplotlib.use("Agg")                      # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

from . import config as C
from .features import FEATURE_NAMES, FEATURE_JUSTIFICATIONS
from .models import LosoResult, rf_factory

plt.rcParams.update({"figure.dpi": 120, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3})


def per_class_report(r: LosoResult, class_names: Dict[int, str]) -> pd.DataFrame:
    rep = classification_report(r.y_true, r.y_pred, output_dict=True, zero_division=0)
    rows = []
    for code, nm in class_names.items():
        k = str(code)
        if k in rep:
            rows.append({"class": nm, "precision": round(rep[k]["precision"], 3),
                         "recall": round(rep[k]["recall"], 3),
                         "f1": round(rep[k]["f1-score"], 3),
                         "support": int(rep[k]["support"])})
    return pd.DataFrame(rows)


def plot_confusion(r: LosoResult, class_names: Dict[int, str], path, title=None):
    labels = list(class_names.keys())
    cm = confusion_matrix(r.y_true, r.y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(cm, display_labels=[class_names[l] for l in labels])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title or f"Confusion matrix — {r.name} (LOSO pooled)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return cm


def plot_per_subject(r: LosoResult, path, title=None):
    s = pd.Series(r.per_subject_f1).sort_values()
    colors = ["#c0392b" if v == s.min() else "#27ae60" if v == s.max() else "#5b8def"
              for v in s.values]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(s.index, s.values, color=colors)
    ax.axhline(r.macro_f1(), ls="--", c="k", lw=1,
               label=f"pooled macro-F1 = {r.macro_f1():.2f}")
    ax.set_ylim(0, 1); ax.set_ylabel("macro-F1"); ax.set_xlabel("held-out subject")
    ax.set_title(title or f"Per-subject LOSO — {r.name}")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return s


def feature_importances(X, y, groups, path, top_k=10):
    """Fit a RandomForest on ALL windows (for interpretation) and plot top-K.

    Note: importances are computed on the full matrix for a stable ranking; the
    *performance* numbers elsewhere all come from held-out LOSO folds.
    """
    from sklearn.impute import SimpleImputer
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=300, max_depth=8,
                                   class_weight="balanced",
                                   random_state=C.RANDOM_STATE, n_jobs=1)
    model.fit(Xi, y)
    imp = pd.Series(model.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    top = imp.head(top_k)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(top.index[::-1], top.values[::-1], color="#5b8def")
    ax.set_xlabel("Gini importance"); ax.set_title(f"Top {top_k} RandomForest feature importances")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return imp


def plot_signals_by_state(sd, path):
    """Step-1 visual: BVP/EDA/TEMP/ACC contrasted across the 4 states (one subject)."""
    from .data_loading import resample_to_common_grid
    df = resample_to_common_grid(sd, target_fs=4)
    sigs = [("BVP", "BVP (a.u.)"), ("EDA", "EDA (µS)"),
            ("TEMP", "Temp (°C)"), ("ACC_mag", "ACC |a| (g)")]
    state_colors = {1: "#2ecc71", 2: "#e74c3c", 3: "#f39c12", 4: "#9b59b6"}
    fig, axes = plt.subplots(len(sigs), 1, figsize=(10, 8), sharex=True)
    for ax, (col, ylab) in zip(axes, sigs):
        ax.plot(df["t_sec"] / 60, df[col], lw=0.5, color="#333")
        ax.set_ylabel(ylab)
        for code, c in state_colors.items():
            mask = df["label"].to_numpy() == code
            if mask.any():
                ax.fill_between(df["t_sec"] / 60, df[col].min(), df[col].max(),
                                where=mask, color=c, alpha=0.12, step="mid")
    axes[-1].set_xlabel("time (min)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3) for c in state_colors.values()]
    axes[0].legend(handles, [C.LABELS[k] for k in state_colors],
                   ncol=4, fontsize=8, loc="upper right")
    fig.suptitle(f"Wrist signals across conditions — {sd.subject}", y=0.995)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
