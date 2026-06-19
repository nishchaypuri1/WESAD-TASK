"""
models.py
=========
Model definitions, imbalance handling, and Leave-One-Subject-Out (LOSO) CV.

Why LOSO and not a random split
-------------------------------
Windows from the same subject are highly correlated (same skin, same baseline
HR, same sensor fit). A random train/test split leaks subject identity and
massively over-states accuracy. LOSO — train on N-1 subjects, test on the
held-out one, repeat — is the only protocol that estimates how the model
generalises to a *new person*, which is exactly the deployment question for a
wearable. It is the standard WESAD evaluation.

Imbalance
---------
Stress is one of four conditions, so stress windows are the minority (~1 in 4
for binary). We default to ``class_weight='balanced'`` (re-weights the loss;
no synthetic samples, no data leakage across the LOSO boundary). SMOTE is
offered as an alternative and is applied *inside* each training fold only.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from . import config as C
from .features import FEATURE_NAMES


# ----------------------------------------------------------------------------
# Matrix preparation
# ----------------------------------------------------------------------------
def make_xy(fm: pd.DataFrame, task: str = "binary"):
    """Return (X, y, groups, class_names) for 'binary' or '3class'."""
    if task == "binary":
        sub = fm.copy()
        y = sub["binary"].to_numpy()
        class_names = {0: "non-stress", 1: "stress"}
    elif task == "3class":
        sub = fm[fm["label"].isin(C.THREE_CLASS_CODES)].copy()
        y = sub["label"].to_numpy()
        class_names = C.THREE_CLASS_NAMES
    else:
        raise ValueError(task)
    X = sub[FEATURE_NAMES].to_numpy(dtype=float)
    groups = sub["subject"].to_numpy()
    return X, y, groups, class_names


# ----------------------------------------------------------------------------
# Model factories (each returns a *fresh* estimator/pipeline per fold)
# ----------------------------------------------------------------------------
def _impute(steps):
    """Prepend median imputation (HRV can be NaN in corrupt windows)."""
    return Pipeline([("impute", SimpleImputer(strategy="median"))] + steps)


def majority_factory() -> Callable[[], object]:
    return lambda: _impute([("clf", DummyClassifier(strategy="most_frequent"))])


def rf_factory(n_estimators=300, max_depth=8) -> Callable[[], object]:
    return lambda: _impute([("clf", RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        class_weight="balanced", random_state=C.RANDOM_STATE, n_jobs=1))])


def xgb_factory(n_estimators=300, max_depth=4, lr=0.1) -> Callable[[], object]:
    # Imbalance handled per-fold via sample_weight in fit (see run_loso).
    return lambda: _impute([("clf", XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=C.RANDOM_STATE, n_jobs=1, tree_method="hist"))])


def smote_rf_factory(n_estimators=300, max_depth=8) -> Callable[[], object]:
    """RandomForest with SMOTE applied inside the training fold (imblearn)."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    return lambda: ImbPipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=C.RANDOM_STATE, k_neighbors=5)),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=C.RANDOM_STATE, n_jobs=1)),
    ])


# ----------------------------------------------------------------------------
# LOSO
# ----------------------------------------------------------------------------
@dataclass
class LosoResult:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    groups: np.ndarray
    per_subject_f1: Dict[str, float]          # macro-F1 per held-out subject

    def macro_f1(self) -> float:
        from sklearn.metrics import f1_score
        return f1_score(self.y_true, self.y_pred, average="macro")

    def accuracy(self) -> float:
        return float(np.mean(self.y_true == self.y_pred))


def _needs_sample_weight(factory) -> bool:
    """XGB has no class_weight arg, so we balance it via sample_weight."""
    est = factory()
    clf = est.named_steps.get("clf") if hasattr(est, "named_steps") else None
    return isinstance(clf, XGBClassifier)


def run_loso(name: str, factory: Callable[[], object],
             X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> LosoResult:
    from sklearn.metrics import f1_score
    subjects = sorted(np.unique(groups))
    y_true_all, y_pred_all, grp_all = [], [], []
    per_subject: Dict[str, float] = {}
    use_sw = _needs_sample_weight(factory)

    # XGBoost needs contiguous 0..K-1 labels; map and invert.
    classes = sorted(np.unique(y))
    to_idx = {c: i for i, c in enumerate(classes)}
    inv = {i: c for c, i in to_idx.items()}

    for s in subjects:
        te = groups == s
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        model = factory()
        y_tr = np.array([to_idx[v] for v in y[tr]])
        if use_sw:
            sw = compute_sample_weight("balanced", y_tr)
            model.fit(X[tr], y_tr, clf__sample_weight=sw)
        else:
            model.fit(X[tr], y_tr)
        pred_idx = model.predict(X[te])
        pred = np.array([inv[int(p)] for p in pred_idx])

        per_subject[str(s)] = float(f1_score(y[te], pred, average="macro"))
        y_true_all.append(y[te]); y_pred_all.append(pred); grp_all.append(groups[te])

    return LosoResult(
        name=name,
        y_true=np.concatenate(y_true_all),
        y_pred=np.concatenate(y_pred_all),
        groups=np.concatenate(grp_all),
        per_subject_f1=per_subject,
    )


def compare_models(X, y, groups, models: List[Tuple[str, Callable]]) -> pd.DataFrame:
    """Run several models under LOSO and return a tidy comparison table."""
    from sklearn.metrics import precision_score, recall_score
    rows = []
    results = {}
    for name, fac in models:
        r = run_loso(name, fac, X, y, groups)
        results[name] = r
        rows.append({
            "model": name,
            "macro_F1": round(r.macro_f1(), 3),
            "accuracy": round(r.accuracy(), 3),
            "precision_macro": round(precision_score(r.y_true, r.y_pred,
                                     average="macro", zero_division=0), 3),
            "recall_macro": round(recall_score(r.y_true, r.y_pred,
                                  average="macro", zero_division=0), 3),
            "best_subject": max(r.per_subject_f1, key=r.per_subject_f1.get),
            "best_F1": round(max(r.per_subject_f1.values()), 3),
            "worst_subject": min(r.per_subject_f1, key=r.per_subject_f1.get),
            "worst_F1": round(min(r.per_subject_f1.values()), 3),
        })
    return pd.DataFrame(rows), results


def tune_random_forest(X, y, groups) -> Tuple[dict, pd.DataFrame]:
    """Light LOSO grid over (n_estimators, max_depth); return best params + table."""
    grid = [(n, d) for n in (150, 300) for d in (4, 8, None)]
    rows = []
    best = (None, -1)
    for n, d in grid:
        r = run_loso(f"rf_n{n}_d{d}", rf_factory(n, d), X, y, groups)
        f1 = r.macro_f1()
        rows.append({"n_estimators": n, "max_depth": str(d), "macro_F1": round(f1, 3)})
        if f1 > best[1]:
            best = ({"n_estimators": n, "max_depth": d}, f1)
    return best[0], pd.DataFrame(rows).sort_values("macro_F1", ascending=False)
