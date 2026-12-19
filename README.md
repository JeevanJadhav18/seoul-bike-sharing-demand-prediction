# Seoul Bike Sharing Demand Prediction

An end-to-end, leak-free Machine Learning project and interactive **Streamlit** dashboard that predicts the number of public bicycles rented per hour in Seoul, South Korea using historical demand, weather conditions, time, season, and holiday information.

---

## Project Overview & Problem Statement

Public bike-sharing systems experience sharp hourly, daily, and seasonal swings in demand. Under-predicting rush-hour peaks leads to empty docking stations and frustrated commuters; over-predicting wastes fleet rebalancing and staffing budgets.

**Objective:** Predict `Rented Bike Count` (hourly rentals) accurately using only information available for the target hour, without target or temporal data leakage, and serve those predictions through an accessible, validated web dashboard.

---

## Dataset Description

- **Source:** `data/raw/SeoulBikeData.csv` (kept strictly unmodified; SHA-256: `D2F7A0F0BA95E82678EAD794429A18A7F696AA3B82C9B9EC34EC47806FF0767B`)
- **Size:** `8,760` hourly rows × `14` columns (`365` days from `2017-12-01` to `2018-11-30`, `24` hours/day)
- **Missing values / duplicates:** `0` missing values, `0` duplicate rows
- **Target:** `Rented Bike Count` (range `0`–`3,556`, mean `704.60`, operational mean `729.16`)
- **Data quality highlights:**
  - `295` rows (`13` dates) have `Functioning Day == "No"` and **100% of them have `0` rentals**. The app handles these deterministically (`prediction = 0`), while regression models train on the `8,465` operational hours.
  - `17` rows in late May 2018 record physically impossible `Humidity(%) == 0`. Rather than dropping valid rental hours, these were repaired row-wise using the physical **Magnus-Tetens equation** (validated at `MAE = 0.237%` across the `8,743` non-zero rows) and flagged via `Humidity_WasRepaired`.

---

## Technology Stack

- **Language:** Python `3.13`
- **Data & Math:** Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `TimeSeriesSplit`, `RandomizedSearchCV`, `TransformedTargetRegressor`)
- **Persistence:** Joblib (`compress=3`)
- **Web Dashboard:** Streamlit
- **Testing:** Pytest

---

## Project Structure

```text
bike-sharing-demand-prediction/
├── app.py                              # Streamlit dashboard (6 pages)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── data/
│   ├── raw/SeoulBikeData.csv           # Original unmodified dataset
│   └── processed/                      # Cleaned & day-aligned chronological splits
├── notebooks/
│   └── eda.ipynb                       # Fully executed Stage 2 EDA notebook
├── src/
│   ├── config.py                       # Centralized paths, columns & settings
│   ├── data_loader.py                  # Encoding-safe CSV loading & schema checks
│   ├── preprocessing.py                # Cleaning, Magnus-Tetens, features & ColumnTransformer
│   ├── eda.py                          # Reusable EDA plotting & outlier utilities
│   ├── train.py                        # Stage 3 CV, tuning, evaluation & artifact export
│   └── predict.py                      # Input validation, inference & 24-hour forecast logic
├── models/
│   ├── best_model_pipeline.joblib      # Saved Random Forest [raw] pipeline
│   ├── preprocessor.joblib             # Extracted fitted ColumnTransformer
│   └── model_metadata.json             # Features, metrics, dates & versions
├── reports/
│   ├── eda_summary.md                  # Written EDA findings
│   ├── model_evaluation_report.md      # Detailed Stage 3 evaluation report
│   ├── user_guide.md                   # End-user guide for the Streamlit app
│   ├── technical_documentation.md      # Architecture, data contracts & tests
│   ├── model_comparison_cv.csv         # 5-fold TimeSeriesSplit CV metrics
│   ├── model_comparison_test.csv       # Final untouched Autumn 2018 test metrics
│   ├── log1p_experiment_comparison.csv # Raw vs log1p comparison
│   ├── feature_importance.csv          # Permutation importance table
│   └── figures/                        # 16 generated EDA & evaluation PNGs
└── tests/
    └── test_app_and_pipeline.py        # 12 automated pytest checks
```

---

## Installation Instructions

```powershell
# 1. Clone or open the project directory
cd D:\bike-sharing-demand-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt
```

---

## Running the Project

### Launch the Streamlit Dashboard
```powershell
.venv\Scripts\streamlit.exe run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Re-run Automated Tests
```powershell
.venv\Scripts\python.exe -m pytest -v tests/
```

### Re-run Training Pipeline *(optional — artifacts already saved)*
```powershell
.venv\Scripts\python.exe -m src.train
```

---

## Model Evaluation Results

Models were selected strictly by **5-fold `TimeSeriesSplit` CV RMSE** on `train_operational.csv` (`6,936` rows, `2017-12-01` – `2018-09-17`), keeping `test_operational.csv` (`1,529` rows, **Autumn 2018 only**, `2018-09-20` – `2018-11-30`) completely untouched until final evaluation.

### Selected Model: `Random Forest [raw]`
- **Training 5-fold CV RMSE:** `311.06` (± `131.98`) | **CV R²:** `0.6579`
- **Final Test MAE (Autumn 2018):** `251.21`
- **Final Test RMSE (Autumn 2018):** `335.77`
- **Final Test R² (Autumn 2018):** `0.6637`
- **End-to-End Full Test (`1,752` hrs incl. `223` closed hrs set to `0`):** MAE `219.24` | RMSE `313.68` | R² `0.7384`

### Test Comparison Summary (Core Models + Baseline)

| Model | Target | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|
| HistGradientBoosting *(runner-up)* | `raw` | **229.25** | **90,244.54** | **300.41** | **0.7308** |
| **Random Forest** *(saved — CV winner)* | `raw` | 251.21 | 112,744.71 | 335.77 | 0.6637 |
| Gradient Boosting (Tuned) | `raw` | 263.95 | 117,086.43 | 342.18 | 0.6508 |
| Gradient Boosting | `raw` | 270.04 | 122,125.79 | 349.47 | 0.6357 |
| Decision Tree | `raw` | 285.21 | 146,161.56 | 382.31 | 0.5641 |
| Baseline (Mean) | `raw` | 472.07 | 363,741.41 | 603.11 | -0.0849 |
| Linear Regression | `raw` | 504.53 | 368,663.13 | 607.18 | -0.0996 |

> **Transparency note:** `HistGradientBoosting [raw]` achieved the strongest score on the untouched Autumn 2018 test set (`RMSE = 300.41`, `R² = 0.7308`), while `Random Forest [raw]` won the strict CV selection rule (`311.06` vs `318.13`). Full CV, `log1p`, and tuning tables are available in [reports/model_evaluation_report.md](reports/model_evaluation_report.md).

---

## Screenshots & Visuals

| Chart | Preview |
|---|---|
| Hourly Demand Patterns | ![Hourly Patterns](reports/figures/02_hourly_patterns.png) |
| Model Performance Comparison | ![Model Comparison](reports/figures/13_model_performance_comparison.png) |
| Actual vs Predicted (Autumn 2018) | ![Actual vs Predicted](reports/figures/14_actual_vs_predicted.png) |
| Feature Importance | ![Feature Importance](reports/figures/16_feature_importance.png) |

*(Add live Streamlit UI screenshots here after launching the dashboard locally, e.g., `Home`, `Single Prediction`, `24-Hour Forecast`, and `Batch Prediction`.)*

---

## Model Artifact Storage Strategy

The trained model artifact `models/best_model_pipeline.joblib` is **`24.86 MB`** (`compress=3`), which is well below GitHub's `100 MB` file limit (and `50 MB` warning threshold), while still large enough as a binary file to bloat Git history if retrained repeatedly.

- **Recommended strategy: Git LFS** (`git-lfs` is already installed locally as `3.8.1`). Track `models/*.joblib` via `.gitattributes` so binary versions stay outside core Git history while remaining deployable directly from the repository.
- **Alternative (external storage):** Host `best_model_pipeline.joblib` in object storage (e.g., Hugging Face Hub, S3, or GitHub Releases) and download it on startup if not present locally. This is helpful if retraining frequently or exceeding Git LFS free bandwidth quotas.
- **Current `.gitignore` note:** `.gitignore` currently ignores `models/*.joblib`, `models/*.json`, `data/processed/*.csv`, and `reports/figures/*.png`. Before deploying from Git, selectively allow the runtime files required by `app.py`:
  - `models/best_model_pipeline.joblib` (`24.86 MB` — via Git LFS)
  - `models/preprocessor.joblib` (`4.36 KB`) and `models/model_metadata.json` (`2.38 KB`)
  - `data/processed/seoul_bike_cleaned.csv` (`2.12 MB`)
  - `reports/figures/*.png` (`16` files, `3.11 MB` total)

---

## Deployment

> **Status:** Prepared for deployment — **not deployed yet**. Verify runtime versions and repository tracking before publishing.

**Recommended Hosting:** **Streamlit Community Cloud** (native Streamlit integration, free tier suitable for portfolio/demo apps, GitHub-connected CI, and Git LFS support).

### Pre-Deployment Checklist
1. **Exact local execution check:**
   ```powershell
   cd D:\bike-sharing-demand-prediction
   .venv\Scripts\python.exe -m pytest -v tests/
   .venv\Scripts\streamlit.exe run app.py
   ```
2. **Pin runtime-critical dependencies** in `requirements.txt` before pushing so cloud builds match the saved Joblib artifact:
   - `python` `3.13.7` (select Python `3.13` in the host settings)
   - `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `joblib==1.6.0`, `streamlit==1.68.0` (needed for `width="stretch"` compatibility)
3. **Initialize Git & push (manual approval required):**
   ```powershell
   git init
   git branch -M main
   git lfs install
   git lfs track "models/*.joblib"
   # Update .gitignore to allow the runtime artifacts listed above, then commit & push
   ```
4. **Deploy on Streamlit Community Cloud:** Connect the GitHub repository, set branch to `main`, entrypoint to `app.py`, and Python version to `3.13`.

---

## Limitations & Future Scope

### Current Limitations
- **Autumn-only chronological test set:** Because the dataset covers exactly one year, an 80/20 chronological split places 100% of the test set in Autumn 2018 (`1,529` operational hours), with only `17` operational Autumn days (`408` rows) in training.
- **Peak under-prediction bias:** On Autumn 2018, `Random Forest [raw]` has a mean residual of `+160.5` bikes/hr, with largest errors during morning (`08:00`) and evening (`18:00`) rush hours.
- **Scenario-based 24-hour forecast:** Uses user-supplied weather values across all 24 hours rather than a live weather API.
- **No lag features:** Intentionally omitted in this tabular deployment so single-row and scenario forecasts work without requiring yesterday's actual rental count.

### Future Scope
- Collect multi-year data to evaluate every season chronologically across full calendar years.
- Re-evaluate `HistGradientBoosting` and other gradient-boosted ensembles (e.g., LightGBM / XGBoost) using rolling-origin multi-year CV.
- Integrate a live hourly weather API (e.g., Open-Meteo / KMA) for real-time 24-hour forecasts.
- Add prediction intervals (quantile regression or conformal prediction) alongside point estimates.
