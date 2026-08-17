# Smartphone Addiction Prediction

Binary classification model predicting smartphone addiction risk from behavioral usage data, built for the Kaggle Playground Series (August 2026) competition.

## Problem

Given behavioral and demographic features (daily screen time, sleep hours, social media/gaming usage, notifications, app opens, stress level, academic/work impact, etc.), predict the probability that an individual is classified as addicted to smartphone use.

## Dataset

- **Train:** ~691K rows, 14 columns
- **Test:** held-out set, same feature schema, no target
- Features are a mix of numerical (screen time, sleep hours, app opens) and categorical (gender, stress level, academic/work impact) variables
- Synthetic, generated for the competition; contains natural class imbalance and feature noise

## Approach

1. **Feature engineering** — derived ratio and interaction features from raw usage columns:
   - Screen time-to-sleep ratio
   - Combined social media + gaming hours
   - Notifications-per-app-open
   - Work/study-to-leisure screen time ratio
   - Weekend vs. weekday screen time delta

2. **Modeling** — ensemble of two gradient boosting frameworks:
   - **LightGBM** (histogram-based, native categorical support)
   - **XGBoost** (hist tree method, label-encoded categoricals)
   
   Both trained with 3-fold stratified cross-validation and early stopping to prevent overfitting.

3. **Ensembling** — out-of-fold predictions from both models blended via weighted averaging, with the blend weight selected by grid search to maximize validation ROC-AUC.

## Results

| Model | OOF ROC-AUC |
|---|---|
| LightGBM | ~0.9608 |
| XGBoost | ~0.9606 |
| **Blended ensemble** | **0.9621** |

Evaluation metric: **ROC-AUC** (competition-specified).

## Why this ceiling

The strongest individual feature (daily screen time) correlates at only ~0.61 with the target — the label carries meaningful noise by design. Heavier hyperparameter tuning (deeper trees, more estimators, additional interaction features) produced negligible gains (<0.001 AUC) over this configuration, indicating the model is near the practical performance ceiling for this dataset rather than underfitting.

## Project structure

```
.
├── smartphone_addiction_prediction.ipynb   # full pipeline: EDA -> features -> training -> submission
├── submission.csv                          # final predictions (Kaggle format)
└── README.md
```

## How to run

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` in the same directory as the notebook
2. Install dependencies:
   ```
   pip install pandas numpy scikit-learn lightgbm xgboost openpyxl
   ```
3. Run all cells in `smartphone_addiction_prediction.ipynb`
4. Output: `submission.csv`

## Tech stack

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost
