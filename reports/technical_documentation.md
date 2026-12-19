# Technical Documentation — Seoul Bike Sharing Demand Prediction

## 1. System Architecture

```text
Raw CSV (read-only)          data/raw/SeoulBikeData.csv
        │
        ▼
Loading & Validation         src/data_loader.py
        │
        ▼
Cleaning & Features          src/preprocessing.py
  • DD/MM/YYYY parsing & chronological sort
  • Magnus-Tetens repair for Humidity(%) == 0
  • Calendar, cyclical (sin/cos) & precipitation flags
  • Day-aligned 80/20 chronological split
        │
        ▼
Training & Evaluation        src/train.py
  • 5-fold TimeSeriesSplit CV on train_operational.csv
  • Raw vs log1p experiment + RandomizedSearchCV (train only)
  • Final untouched eval on test_operational.csv (Autumn 2018)
  • Joblib export (compress=3)
        │
        ▼
Inference & Validation       src/predict.py
  • Single, 24-hour scenario & batch CSV validation
  • Deterministic rule: Functioning Day == 'No' → 0
  • Non-negative clipping & leakage guardrails
        │
        ▼
Streamlit Dashboard          app.py  (6 pages, cached resources)
```

---

## 2. Data Contract & Anti-Leakage Guarantees

### Required Inference Inputs (`REQUIRED_INPUT_COLUMNS`, 13 fields)
- `Date` (`DD/MM/YYYY` or `YYYY-MM-DD`)
- `Hour` (integer `0`–`23`)
- `Temperature(°C)` (`-40.0` to `55.0`)
- `Humidity(%)` (`0.0` to `100.0`; `0` triggers Magnus-Tetens repair + warning)
- `Wind speed (m/s)` (`0.0` to `40.0`)
- `Visibility (10m)` (`0.0` to `5000.0`)
- `Dew point temperature(°C)` (`-50.0` to `45.0`)
- `Solar Radiation (MJ/m2)` (`0.0` to `10.0`)
- `Rainfall(mm)` (`0.0` to `200.0`)
- `Snowfall (cm)` (`0.0` to `100.0`)
- `Seasons` (`Winter`, `Spring`, `Summer`, `Autumn`)
- `Holiday` (`No Holiday`, `Holiday`)
- `Functioning Day` (`Yes`, `No`)

### Model Feature Vector (`MODEL_FEATURES`, 25 inputs → 29 transformed)
- **Numeric (23):** 9 raw numeric/weather columns + `Year`, `Month`, `Day`, `DayOfWeek`, `IsWeekend`, `IsRushHour`, `Hour_sin`, `Hour_cos`, `Month_sin`, `Month_cos`, `DayOfWeek_sin`, `DayOfWeek_cos`, `IsRaining`, `IsSnowing`.
- **Categorical (2):** `Seasons` (4 one-hot columns), `Holiday` (2 one-hot columns).
- **Explicitly blocked columns (`verify_target_separation`):** `Rented Bike Count`, `DateTime`, `Date_parsed`, `DayName`, `Humidity_WasRepaired`, `Functioning Day`.
- In batch CSV uploads, if `Rented Bike Count` is present, it is dropped before feature preparation and a user-facing warning is emitted.

---

## 3. Preprocessing Pipeline Details (`src/preprocessing.py`)

- **Magnus-Tetens repair:** Computes `RH = 100 * exp((a * Td)/(b + Td) - (a * T)/(b + T))` with `a = 17.625`, `b = 243.04 °C`, clipped to `[0, 100]`. Validated on `8,743` non-zero rows of the raw dataset (`MAE = 0.237%`, `RMSE = 0.805%`, `99.89%` within `±2%`).
- **`ColumnTransformer`:**
  - Numeric pipeline: `SimpleImputer(strategy="median")` + optional `StandardScaler()` (enabled for `Linear Regression`, disabled for tree ensembles).
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(categories=[VALID_SEASONS, VALID_HOLIDAYS], handle_unknown="ignore", sparse_output=False)`.
  - Fitted strictly inside each CV fold and finally on `train_operational.csv` only.
- **Cross-module pickle safety:** `safe_expm1` lives in `src/preprocessing.py` rather than `src/train.py` so `joblib.load()` never depends on `__main__`.

---

## 4. Saved Model Artifacts (`models/`)

| Artifact | Purpose | Details |
|---|---|---|
| `best_model_pipeline.joblib` | Full `Pipeline(preprocessor + RandomForestRegressor)` | `24.86 MB` (`compress=3`), `n_estimators=200`, `random_state=42`, `raw` target |
| `preprocessor.joblib` | Standalone fitted `ColumnTransformer` | `4.36 KB`, outputs `29` features |
| `model_metadata.json` | Schema, split dates, CV/test metrics, library versions | Used by `app.py` and `tests/` for single-source-of-truth verification |

---

## 5. Automated Testing (`tests/test_app_and_pipeline.py`)

`12` pytest tests verify:
1. Model and metadata loading & metric consistency
2. Single operational prediction returns valid non-negative integer
3. Non-functioning day (`'No'`) returns `0` without calling the model
4. Negative model outputs are clipped to `0` across single, batch, and 24-hour forecast
5. Pipeline receives the exact `MODEL_FEATURES` column list and order
6. Valid batch CSV preserves input columns and handles mixed `'Yes'`/`'No'` rows
7. Batch CSV safely ignores `Rented Bike Count` if uploaded
8. Batch validation rejects empty CSVs, missing columns, invalid categories, NaNs, and out-of-range values
9. Single input validation rejects missing fields, invalid dates, out-of-range/fractional hours, negative precipitation, and invalid seasons
10. Zero-humidity warning and Magnus-Tetens repair path succeed
11. 24-hour forecast returns exactly `24` rows (`Hour 0..23`) for open and closed days
12. Leakage guardrail raises on forbidden target/operational columns

Additional verification:
- `py_compile` across `app.py`, `src/*.py`, and `tests/test_app_and_pipeline.py`
- `streamlit.testing.v1.AppTest` across all 6 pages + form submissions
- Headless Streamlit server `/_stcore/health` check

---

## 6. Deployment Notes

Before deploying externally:
- Ensure `models/best_model_pipeline.joblib` (~24.9 MB) is accessible to the deployment host (note `.gitignore` currently ignores `models/*.joblib` for clean local git history — track with Git LFS or cloud object storage if deploying from Git).
- Pin exact library versions matching `models/model_metadata.json` (`scikit-learn==1.10.0`, `pandas==3.1.2`, `numpy==2.5.5`, `joblib==1.6.0`) to avoid pickle compatibility warnings.
- Remove any local-only absolute paths (none exist in `app.py` or `src/` — all paths resolve dynamically from `PROJECT_ROOT`).
