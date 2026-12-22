# Models — Multi-Disease Prediction System

This folder stores the saved preprocessing pipelines and (from Week 3 onwards) the trained models for all three diseases.

## Current Contents

### `preprocessors/` (Week 2 — Fitted on Training Data Only)
All three `scikit-learn` `ColumnTransformer` pipelines were fitted strictly on `X_train` to prevent data leakage and saved with `joblib` (using `scikit-learn 1.9.1`).

| File | Disease | Input Features | Output Features | Split Method |
|---|---|---|---|---|
| `diabetes_preprocessor.joblib` | Diabetes | 8 numeric | 8 numeric | Stratified (`80/20`) |
| `heart_disease_preprocessor.joblib` | Heart Disease | 9 numeric, 11 categorical | 36 (scaled + one-hot) | Stratified (`80/20`) |
| `parkinsons_preprocessor.joblib` | Parkinson's Disease | 22 numeric | 22 numeric | `GroupShuffleSplit` by patient ID (`80/20` patients) |

*Note: Fixed row-level cleaning (duplicate removal, converting impossible zeros to `NaN` in Diabetes, and text/casing cleanup in Heart Disease) must be applied before calling `.transform()` on new data.*

## Planned Structure (Upcoming Weeks)
- `tabular/` — Trained ML models (`.pkl` / `.joblib`) for Diabetes, Heart Disease, and Parkinson's.
- `images/` — Deep Learning transfer-learning models (Diabetic Retinopathy, ECG, and Brain fMRI). Weights exceeding GitHub's 100 MB limit will be hosted externally (Google Drive / Hugging Face) and linked here.
