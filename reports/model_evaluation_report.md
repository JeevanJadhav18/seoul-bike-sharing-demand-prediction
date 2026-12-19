# Stage 3: Model Training, Comparison & Evaluation Report

**Project:** Seoul Bike Sharing Demand Prediction  
**Training Set:** `data/processed/train_operational.csv` (`6,936` operational hours, `2017-12-01` – `2018-09-17`, `25` input features)  
**Test Set (Untouched Until Final Evaluation):** `data/processed/test_operational.csv` (`1,529` operational hours, `2018-09-20` – `2018-11-30`, **Autumn only**)  
**Full-System End-to-End Check:** `data/processed/test_full.csv` (`1,752` hours: `1,529` operational + `223` non-functioning hours zeroed by deterministic rule)  
**Selection Rule:** Lowest **5-fold `TimeSeriesSplit` CV RMSE** on `train_operational.csv` (strictly zero test-set peeking)  
**Random Seed:** `42` | **Raw CSV Unchanged:** SHA-256 `D2F7A0F0BA95E82678EAD794429A18A7F696AA3B82C9B9EC34EC47806FF0767B`

---

## 1. Executive Summary

- **Selected Model (by strict `TimeSeriesSplit` CV):** **`Random Forest [raw]`** (`CV RMSE = 311.06 ± 131.98`, `CV MAE = 222.00`, `CV R² = 0.6579`).
  - **Untouched Test Performance (`test_operational.csv`):** **MAE = `251.21`**, **MSE = `112,744.71`**, **RMSE = `335.77`**, **R² = `0.6637`**.
  - **Full-System Test Performance (`test_full.csv`, with non-functioning rule):** **MAE = `219.24`**, **MSE = `98,394.22`**, **RMSE = `313.68`**, **R² = `0.7384`**.
  - Saved artifact: `models/best_model_pipeline.joblib` (`24.86 MB`, `compress=3`), `models/preprocessor.joblib`, `models/model_metadata.json`.
- **Notable Runner-Up (Best Score on Untouched Autumn Test Set):** **`HistGradientBoosting [raw]`**
  - **CV:** `RMSE = 318.13 ± 140.89`, `MAE = 227.22`, `R² = 0.6206`.
  - **Untouched Test (`test_operational.csv`):** **MAE = `229.25`**, **MSE = `90,244.54`**, **RMSE = `300.41`**, **R² = `0.7308`**.
  - *Why wasn't `HistGradientBoosting [raw]` saved as the winner?* Because strict anti-leakage methodology forbids switching models after looking at the test set. In early expanding `TimeSeriesSplit` folds (smaller Winter/Spring windows), Random Forest had slightly lower average CV RMSE (`311.06` vs `318.13`). On the full-year Autumn test set, however, `HistGradientBoosting [raw]` generalized notably better (`-35.36` RMSE, `+0.0671` R²). If a multi-year dataset or rolling-origin seasonal CV is introduced later, `HistGradientBoosting` is the strongest candidate to re-evaluate.

---

## 2. Plain-Language Guide to the Models

| Model | Simple Explanation | Scaling Needed? |
|---|---|---|
| **Baseline (Mean)** | Always predicts the average training demand. Sanity check — any real model must beat it. | No |
| **Linear Regression** | Fits a single straight-line weighted sum of features. Fast and interpretable, but struggles with non-linear hourly/weather interactions and correlated features. | Yes (`StandardScaler`) |
| **Decision Tree** | Splits data into if/else rules (e.g., "is it rush hour? is it warm?"). Captures non-linear patterns but overfits easily on its own. | No |
| **Random Forest** | Averages many independent decision trees trained on bootstrapped samples. Reduces variance and overfitting while staying robust. | No |
| **Gradient Boosting** | Builds shallow trees sequentially, where each new tree corrects errors made by the previous trees. | No |
| **HistGradientBoosting** | Fast histogram-based gradient boosting inspired by LightGBM. Handles large tabular data efficiently with built-in binning and regularization. | No |

---

## 3. Time-Aware Cross-Validation Results (`train_operational.csv`)

Evaluated using **`TimeSeriesSplit(n_splits=5)`** strictly inside the training set. All preprocessing (`SimpleImputer`, `OneHotEncoder`, optional `StandardScaler`) was fit inside each CV fold via scikit-learn `Pipeline`.

| Model | Target | CV MAE | CV RMSE (± Std) | CV R² | CV Time (s) |
|---|---|---:|---:|---:|---:|
| **Random Forest** | `raw` | **222.00** | **311.06** (± 131.98) | 0.6579 | 2.21 |
| Random Forest (Tuned) | `raw` | 222.00 | 311.06 (± 131.98) | 0.6579 | 29.80 |
| Gradient Boosting (Tuned) | `raw` | — | 314.34 | **0.6627** | 102.20 |
| HistGradientBoosting (Tuned) | `raw` | — | 317.41 | 0.6272 | 57.10 |
| HistGradientBoosting | `raw` | 227.22 | 318.13 (± 140.89) | 0.6206 | 1.54 |
| Gradient Boosting | `raw` | 238.40 | 323.96 (± 142.38) | 0.6400 | 2.54 |
| Random Forest | `log1p` | 237.05 | 336.38 (± 153.09) | 0.5930 | 2.30 |
| Decision Tree | `log1p` | 249.23 | 360.12 (± 125.70) | 0.5394 | 0.22 |
| Decision Tree | `raw` | 261.90 | 366.40 (± 139.95) | 0.5450 | 0.21 |
| HistGradientBoosting | `log1p` | 261.39 | 370.48 (± 190.54) | 0.4846 | 1.27 |
| Gradient Boosting | `log1p` | 288.61 | 403.35 (± 206.92) | 0.4318 | 2.54 |
| Linear Regression | `raw` | 445.22 | 567.10 (± 336.88) | -0.1387 | 0.12 |
| Linear Regression | `log1p` | 425.78 | 615.28 (± 342.63) | -0.2033 | 0.13 |
| Baseline (Mean) | `raw` | 517.01 | 685.70 (± 290.86) | -0.4729 | 0.16 |

*(Exact unrounded values stored in [model_comparison_cv.csv](file:///d:/bike-sharing-demand-prediction/reports/model_comparison_cv.csv).)*

**Tuned best parameters (selected via `RandomizedSearchCV` on `train_operational.csv` only, `raw` target):**
- **Random Forest (Tuned):** `n_estimators=200`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=1.0`, `max_depth=None` *(matched the default configuration, confirming the default RF was already optimal in the grid).*
- **Gradient Boosting (Tuned):** `n_estimators=250`, `learning_rate=0.08`, `max_depth=3`, `subsample=1.0`, `min_samples_leaf=5` *(improved CV RMSE from `323.96` → `314.34`).*
- **HistGradientBoosting (Tuned):** `max_iter=200`, `learning_rate=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=15`, `l2_regularization=0.0` *(slightly improved CV RMSE from `318.13` → `317.41`).*

---

## 4. Final Evaluation on Untouched Chronological Test Set (`test_operational.csv`)

Predictions are clipped at `>= 0` (bike rental counts cannot be negative).

| Rank (Test RMSE) | Model | Target | MAE | MSE | RMSE | R² | Selected by CV? |
|---:|---|---|---:|---:|---:|---:|:---:|
| 1 | HistGradientBoosting | `raw` | **229.25** | **90,244.54** | **300.41** | **0.7308** | No |
| 2 | HistGradientBoosting (Tuned) | `raw` | 245.61 | 97,696.35 | 312.56 | 0.7086 | No |
| **3** | **Random Forest** | **`raw`** | **251.21** | **112,744.71** | **335.77** | **0.6637** | **Yes** |
| 4 | Random Forest (Tuned) | `raw` | 251.21 | 112,744.71 | 335.77 | 0.6637 | No |
| 5 | Gradient Boosting (Tuned) | `raw` | 263.95 | 117,086.43 | 342.18 | 0.6508 | No |
| 6 | Gradient Boosting | `raw` | 270.04 | 122,125.79 | 349.47 | 0.6357 | No |
| 7 | Gradient Boosting | `log1p` | 270.32 | 136,239.07 | 369.11 | 0.5936 | No |
| 8 | Random Forest | `log1p` | 278.60 | 141,684.56 | 376.41 | 0.5774 | No |
| 9 | Decision Tree | `log1p` | 275.75 | 145,775.16 | 381.81 | 0.5652 | No |
| 10 | Decision Tree | `raw` | 285.21 | 146,161.56 | 382.31 | 0.5641 | No |
| 11 | HistGradientBoosting | `log1p` | 297.89 | 147,565.62 | 384.14 | 0.5599 | No |
| 12 | Linear Regression | `log1p` | 463.88 | 337,320.15 | 580.79 | -0.0061 | No |
| 13 | Baseline (Mean) | `raw` | 472.07 | 363,741.41 | 603.11 | -0.0849 | No |
| 14 | Linear Regression | `raw` | 504.53 | 368,663.13 | 607.18 | -0.0996 | No |

*(Exact values stored in [model_comparison_test.csv](file:///d:/bike-sharing-demand-prediction/reports/model_comparison_test.csv).)*

### Why did Linear Regression perform worse than the mean baseline?
1. **Non-linear interactions:** Bike demand depends strongly on *combinations* like `(Hour = 18 AND IsWeekend = 0 AND Temperature ≈ 22°C AND Rainfall = 0)` — a single additive plane cannot represent bimodal rush hours or rain shutdowns.
2. **Multicollinearity & extrapolation:** `Temperature(°C)` and `Dew point temperature(°C)` correlate at `r = 0.9128`, and linear coefficients fitted across `Winter → Spring → Summer` extrapolate poorly into the unseen `Autumn` calendar period (`Year`, `Month`, `Month_sin/cos`).

---

## 5. `log1p` Target Transformation Experiment

Applying `TransformedTargetRegressor(func=log1p, inverse_func=safe_expm1)` reduced target skewness from `1.140` to `-0.770`, **but hurt performance on all three ensemble models**:

| Model | Test RMSE (`raw`) | Test RMSE (`log1p`) | RMSE Δ (`log1p − raw`) | Test R² (`raw`) | Test R² (`log1p`) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 607.18 | 580.79 | **-26.39** | -0.0996 | -0.0061 |
| Decision Tree | 382.31 | 381.81 | -0.50 | 0.5641 | 0.5652 |
| Random Forest | **335.77** | 376.41 | **+40.64** | **0.6637** | 0.5774 |
| Gradient Boosting | **349.47** | 369.11 | **+19.64** | **0.6357** | 0.5936 |
| HistGradientBoosting | **300.41** | 384.14 | **+83.73** | **0.7308** | 0.5599 |

**Interpretation:** Training with MSE in `log1p` space puts heavy weight on small relative errors during low-demand overnight hours (e.g., predicting `20` vs `40` bikes) while under-penalizing large absolute errors during rush-hour peaks (e.g., predicting `1,600` vs `2,400` bikes). In addition, naive `expm1` inversion introduces downward bias (Jensen's inequality). For ensemble models evaluated on raw-scale RMSE/MAE, keeping the **`raw` target** was clearly superior.

---

## 6. Diagnostics & Feature Importance (`Random Forest [raw]`)

- **Residual analysis (`15_residual_analysis.png`):**
  - **Mean residual (Actual − Predicted) = `+160.5` bikes/hr** on the Autumn 2018 test set, indicating systematic under-prediction of peak Autumn commute demand.
  - Hourly error peaks sharply at rush hours: **`08:00`** (MAE ~`680`) and **`18:00`** (MAE ~`550`), while overnight errors (`03:00–05:00`) are lowest (`< 100`).
- **Top 10 Permutation Importances (`16_feature_importance.png`, computed on `train_operational.csv`, `n_repeats=10`):**
  1. `Temperature(°C)` (`+537.58 ± 5.10` RMSE)
  2. `Hour` (`+384.15 ± 5.73`)
  3. `Solar Radiation (MJ/m2)` (`+207.29 ± 3.96`)
  4. `IsRushHour` (`+175.64 ± 3.49`)
  5. `Humidity(%)` (`+141.33 ± 3.52`)
  6. `Hour_sin` (`+115.38 ± 1.51`)
  7. `Dew point temperature(°C)` (`+81.32 ± 1.63`)
  8. `Hour_cos` (`+59.95 ± 0.91`)
  9. `Rainfall(mm)` (`+48.46 ± 1.93`)
  10. `Month` (`+41.40 ± 0.66`)

---

## 7. Key Limitations & How Non-Functioning Days Are Handled

### Autumn-Only Test Set Limitation
Because the dataset spans exactly one year (`2017-12-01` – `2018-11-30`), the chronological 80/20 split places:
- **Training (`6,936` operational rows):** `Summer` (`2,208`), `Winter` (`2,160`), `Spring` (`2,160`), and only `17` operational days (`408` rows) of `Autumn`.
- **Testing (`1,529` operational rows):** **`100%` Autumn** (`2018-09-20` – `2018-11-30`).

Consequently, test metrics reflect **Autumn generalization** rather than full-year performance across Winter/Spring/Summer, and tree-based bagging (`Random Forest`) under-predicts Autumn demand when cooler late-October/November commute behavior exceeds earlier cool-season training data.

### Handling Non-Functioning Days in the Final Application
In the dataset, **`Functioning Day == 'No'` deterministically corresponds to `0` rentals (`295/295` rows)**, whereas all `'Yes'` rows have `> 0` rentals (`8,465/8,465`). Therefore, the Stage 4 Streamlit application will implement a **two-step inference rule**:
1. If `Functioning Day == 'No'`, immediately return **`0`** (no model call needed; avoids wasting regression capacity on system closures).
2. If `Functioning Day == 'Yes'`, engineer features, pass inputs through `models/best_model_pipeline.joblib`, and clip predictions to `>= 0` (rounded to the nearest integer bike count for display).

Validated end-to-end on `test_full.csv` (`1,752` rows = `1,529` operational + `223` closed hours):
- **MAE = `219.24`**, **MSE = `98,394.22`**, **RMSE = `313.68`**, **R² = `0.7384`**.

---

## 8. Generated Files & Artifacts

- **Training script:** [src/train.py](file:///d:/bike-sharing-demand-prediction/src/train.py)
- **Saved model artifacts (`models/`):**
  - [best_model_pipeline.joblib](file:///d:/bike-sharing-demand-prediction/models/best_model_pipeline.joblib) (`24,855,404` bytes)
  - [preprocessor.joblib](file:///d:/bike-sharing-demand-prediction/models/preprocessor.joblib) (`4,364` bytes)
  - [model_metadata.json](file:///d:/bike-sharing-demand-prediction/models/model_metadata.json) (`2,382` bytes)
- **Evaluation tables (`reports/`):**
  - [model_comparison_cv.csv](file:///d:/bike-sharing-demand-prediction/reports/model_comparison_cv.csv)
  - [model_comparison_test.csv](file:///d:/bike-sharing-demand-prediction/reports/model_comparison_test.csv)
  - [log1p_experiment_comparison.csv](file:///d:/bike-sharing-demand-prediction/reports/log1p_experiment_comparison.csv)
  - [feature_importance.csv](file:///d:/bike-sharing-demand-prediction/reports/feature_importance.csv)
- **Charts (`reports/figures/`):**
  - [13_model_performance_comparison.png](file:///d:/bike-sharing-demand-prediction/reports/figures/13_model_performance_comparison.png)
  - [14_actual_vs_predicted.png](file:///d:/bike-sharing-demand-prediction/reports/figures/14_actual_vs_predicted.png)
  - [15_residual_analysis.png](file:///d:/bike-sharing-demand-prediction/reports/figures/15_residual_analysis.png)
  - [16_feature_importance.png](file:///d:/bike-sharing-demand-prediction/reports/figures/16_feature_importance.png)
