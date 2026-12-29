# `ml_engine/` — Telemetry Analysis, Anomaly Detection & Threat Classification

- **Status:** Phases 1–3 complete (CIC-IDS2017 pipeline, 4 benchmarked anomaly detectors, 7 supervised classifier runs + `xgboost_balanced` + `TreeExplainer` SHAP & decoupled inference). **Milestone A reached.**
- **Primary Stack:** Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, PyTorch (optional autoencoder/DL)
- **Blueprint Mapping:** Component A (Network Behaviour Analysis), Component B (ML Anomaly Detection), Component C (Supervised Threat Classification)

## Submodules

- `preprocessing/` — Dataset-specific loaders, schema validation, cleaning, provenance tracking, group-aware train/val/test splits
- `feature_engineering/` — Flow durations, packet/byte counts & rates, connection frequencies, window statistics
- `anomaly_detection/` — Baseline + Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, optional Autoencoder
- `classification/` — Logistic Regression, Decision Tree, Random Forest, XGBoost, optional Neural Network (dataset-supported labels only)
- `explainability/` — SHAP local and global feature attributions (remember: attribution ≠ causality)
- `training/` — Offline, reproducible training scripts with versioned model artifacts
- `evaluation/` — Per-class precision/recall/F1, confusion matrices, ROC-AUC where appropriate, FPR, detection delay

## Guardrails

- Keep dataset-specific preprocessing separate; do not blindly merge datasets.
- Fit all preprocessing strictly on training data to prevent leakage; use group-aware splits.
- Anomaly scores must not be presented as calibrated probabilities unless calibrated and evaluated.
