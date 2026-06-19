#!/usr/bin/env python3
"""
run_pipeline.py
===============
End-to-end, non-interactive run of Steps 1-4. Produces every deliverable in
``outputs/``: the feature matrix (+ justifications), EDA/quality artefacts,
model-comparison tables, per-class reports, confusion matrices, per-subject
LOSO charts, and feature importances.

Usage
-----
    # 1) make sure data exists (synthetic stand-in, or drop real WESAD in data/WESAD)
    python -m src.make_synthetic_wesad --subjects 6
    # 2) run everything
    python run_pipeline.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config as C
from src.data_loading import (load_subject, real_data_available,
                              class_distribution, data_quality_report)
from src.features import (build_feature_matrix, extract_subject_features,
                          FEATURE_JUSTIFICATIONS)
from src import models as M
from src import evaluate as E

OUT = C.OUTPUT_DIR


def banner(msg):
    print("\n" + "=" * 70 + f"\n{msg}\n" + "=" * 70)


def main():
    if not real_data_available():
        print("No data found under data/WESAD. Generate synthetic data first:")
        print("    python -m src.make_synthetic_wesad --subjects 6")
        sys.exit(1)

    subjects = [s for s in C.ALL_SUBJECTS if (C.DATA_DIR / s / f"{s}.pkl").exists()]
    print(f"Subjects found: {subjects}")

    # ---- STEP 1: EDA, class distribution, data quality ---------------------
    banner("STEP 1 — Data loading, EDA, class distribution, data quality")
    dist_rows = {}
    quality = {}
    for s in subjects:
        sd = load_subject(s)
        dist_rows[s] = class_distribution(sd)
        quality[s] = data_quality_report(sd)
    dist = pd.DataFrame(dist_rows).T.fillna(0).round(1)
    dist.to_csv(OUT / "class_distribution_seconds.csv")
    print("Class distribution (seconds per condition):"); print(dist)
    (OUT / "data_quality_report.json").write_text(json.dumps(quality, indent=2))
    print(f"\nData-quality report -> {OUT/'data_quality_report.json'}")

    # signal-by-state figure for the first subject
    E.plot_signals_by_state(load_subject(subjects[0]), OUT / "step1_signals_by_state.png")
    print(f"Signal-by-state figure -> {OUT/'step1_signals_by_state.png'}")

    # ---- STEP 2: feature engineering --------------------------------------
    banner("STEP 2 — Feature engineering (60 s windows, 50% overlap)")
    fm = build_feature_matrix(subjects)
    fm.to_csv(OUT / "feature_matrix.csv", index=False)
    print(f"Feature matrix: {fm.shape[0]} windows x {len(FEATURE_JUSTIFICATIONS)} features")
    print(f"  -> {OUT/'feature_matrix.csv'}")
    just = pd.DataFrame({"feature": list(FEATURE_JUSTIFICATIONS),
                         "physiological_justification": list(FEATURE_JUSTIFICATIONS.values())})
    just.to_csv(OUT / "feature_justifications.csv", index=False)
    print("Per-class feature means:")
    print(fm.groupby("label_name")[list(FEATURE_JUSTIFICATIONS)].mean().round(2).T)

    # ---- STEP 3: model training & comparison (BINARY) ----------------------
    banner("STEP 3 — Model training & comparison (binary: stress vs non-stress)")
    Xb, yb, gb, cn_b = M.make_xy(fm, "binary")
    print(f"Binary class balance: {pd.Series(yb).value_counts().to_dict()} "
          f"(1=stress)  -> stress fraction = {yb.mean():.2f}")

    best_rf, rf_grid = M.tune_random_forest(Xb, yb, gb)
    rf_grid.to_csv(OUT / "rf_tuning_grid_binary.csv", index=False)
    print("RandomForest LOSO tuning grid (binary):"); print(rf_grid.to_string(index=False))
    print(f"Best RF params: {best_rf}")

    model_list = [
        ("majority_baseline", M.majority_factory()),
        ("random_forest", M.rf_factory(**best_rf)),
        ("xgboost", M.xgb_factory()),
        ("smote_random_forest", M.smote_rf_factory(**best_rf)),
    ]
    table_b, results_b = M.compare_models(Xb, yb, gb, model_list)
    table_b.to_csv(OUT / "model_comparison_binary.csv", index=False)
    print("\nBINARY model comparison (LOSO):"); print(table_b.to_string(index=False))

    # ---- STEP 4: evaluation (binary) --------------------------------------
    banner("STEP 4 — Evaluation & honest reporting (binary)")
    best_name = table_b.sort_values("macro_F1", ascending=False).iloc[0]["model"]
    if best_name == "majority_baseline":
        best_name = "random_forest"
    rb = results_b[best_name]
    print(f"Best non-trivial model: {best_name}")
    pcr = E.per_class_report(rb, cn_b)
    pcr.to_csv(OUT / "per_class_report_binary.csv", index=False)
    print("Per-class report:"); print(pcr.to_string(index=False))
    E.plot_confusion(rb, cn_b, OUT / "step4_confusion_binary.png",
                     title=f"Confusion — {best_name} (binary, LOSO)")
    ps = E.plot_per_subject(rb, OUT / "step4_per_subject_binary.png",
                            title=f"Per-subject LOSO macro-F1 — {best_name} (binary)")
    print(f"Per-subject macro-F1:\n{ps.round(3).to_string()}")
    print(f"BEST subject  : {ps.idxmax()} (F1={ps.max():.3f})")
    print(f"WORST subject : {ps.idxmin()} (F1={ps.min():.3f})")

    imp = E.feature_importances(Xb, yb, gb, OUT / "step4_feature_importances.png")
    imp.round(4).to_csv(OUT / "feature_importances_binary.csv", header=["importance"])
    print("Top feature importances:"); print(imp.head(10).round(4).to_string())

    # ---- STEP 3b/4b: 3-class (stretch) ------------------------------------
    banner("STEP 3b/4b — 3-class (baseline / stress / amusement)")
    try:
        X3, y3, g3, cn3 = M.make_xy(fm, "3class")
        table3, results3 = M.compare_models(X3, y3, g3, [
            ("majority_baseline", M.majority_factory()),
            ("random_forest", M.rf_factory(**best_rf)),
            ("xgboost", M.xgb_factory()),
        ])
        table3.to_csv(OUT / "model_comparison_3class.csv", index=False)
        print("3-CLASS model comparison (LOSO):"); print(table3.to_string(index=False))
        best3 = table3.sort_values("macro_F1", ascending=False).iloc[0]["model"]
        if best3 == "majority_baseline":
            best3 = "random_forest"
        r3 = results3[best3]
        E.per_class_report(r3, cn3).to_csv(OUT / "per_class_report_3class.csv", index=False)
        E.plot_confusion(r3, cn3, OUT / "step4_confusion_3class.png",
                         title=f"Confusion — {best3} (3-class, LOSO)")
        print("3-class per-class report:")
        print(E.per_class_report(r3, cn3).to_string(index=False))
    except Exception as e:
        print(f"3-class skipped: {e}")

    # ---- write the markdown model-comparison table ------------------------
    md = ["# Model comparison (LOSO cross-validation)\n",
          "## Binary — stress vs non-stress\n",
          table_b.to_markdown(index=False), "\n\n## 3-class — baseline / stress / amusement\n"]
    try:
        md.append(pd.read_csv(OUT / "model_comparison_3class.csv").to_markdown(index=False))
    except Exception:
        md.append("_3-class run unavailable._")
    (OUT / "model_comparison.md").write_text("\n".join(md))
    banner("DONE — all artefacts written to outputs/")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
