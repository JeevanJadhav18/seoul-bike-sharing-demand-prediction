# Exploratory Data Analysis (EDA) Summary — Seoul Bike Sharing Demand Prediction

**Dataset:** `data/raw/SeoulBikeData.csv` (read-only, SHA-256 unchanged: `D2F7A0F0BA95E82678EAD794429A18A7F696AA3B82C9B9EC34EC47806FF0767B`)  
**Dimensions:** `8,760` hourly rows × `14` raw columns (`365` days, `2017-12-01` to `2018-11-30`, `24` hours/day)  
**Encoding:** `utf-8` | **Missing values:** `0` | **Duplicate rows:** `0`  
**Notebook:** [notebooks/eda.ipynb](file:///d:/bike-sharing-demand-prediction/notebooks/eda.ipynb) (executed cleanly in `.venv`, all 12 code cells succeeded)

---

## 1. Key Findings

### 1.1 Bike Demand Distribution
- **All hours (`n = 8,760`):** mean `704.60`, median `504.50`, std `645.00`, min `0`, max `3,556`, skewness `1.153`.
- **Operational hours (`Functioning Day == 'Yes'`, `n = 8,465`):** mean `729.16`, median `542.00`, std `642.35`, min `2`, max `3,556`, skewness `1.140`.
- Demand is right-skewed; applying `log1p` compresses the skew to `-0.770` (worth testing as a target transform option in Stage 3).
- Figure: `reports/figures/01_demand_distribution.png`

### 1.2 Hourly Rental Patterns
- **Overall peak:** `18:00` (mean `1,554.0` bikes/hr); **lowest:** `04:00` (mean `137.5` bikes/hr).
- **Weekday bimodal commute pattern:** sharp morning peak at `08:00` (`1,306.0`) and stronger evening peaks at `18:00` (`1,724.1`) and `19:00` (`1,306.4`).
- **Weekend leisure pattern:** single broad afternoon curve peaking at `17:00` (`1,161.0`), `18:00` (`1,135.6`), and `16:00` (`1,090.9`) with no morning commute spike.
- Figure: `reports/figures/02_hourly_patterns.png`

### 1.3 Daily, Weekly & Monthly Trends
- **Highest daily mean (all hours):** `2018-06-13` (`1,506.2` bikes/hr).
- **Lowest operational daily mean:** `2018-04-23` (`40.7` bikes/hr).
- **Monthly mean operational demand:**
  - Winter trough: `2017-12` (`249.1`), `2018-01` (`201.6`), `2018-02` (`225.9`).
  - Ramp-up: `2018-03` (`511.6`), `2018-04` (`753.2`), `2018-05` (`982.1`).
  - Peak: `2018-06` (`1,245.7`), followed by mid-summer dip during peak heat/monsoon in `2018-07` (`987.2`) and `2018-08` (`876.2`).
  - Second peak: `2018-09` (`1,079.5`), `2018-10` (`978.5`), then cooling in `2018-11` (`718.7`).
- **Day of week (operational mean):** Friday (`776.4`) and Wednesday (`770.0`) are highest; Sunday (`637.4`) is lowest.
- Figure: `reports/figures/03_daily_and_monthly_demand.png`

### 1.4 Seasonal & Holiday Demand
- **Seasonal operational demand:**
  - `Summer` (`n = 2,208`): mean `1,034.1`, median `905.5`, max `3,556`
  - `Autumn` (`n = 1,937`): mean `924.1`, median `856.0`, max `3,298`
  - `Spring` (`n = 2,160`): mean `746.3`, median `599.0`, max `3,251`
  - `Winter` (`n = 2,160`): mean `225.5`, median `203.0`, max `937`
- **Holiday vs Non-Holiday (operational hours):**
  - `No Holiday` (`n = 8,057`): mean `739.3`, median `561.0`
  - `Holiday` (`n = 408`): mean `529.2`, median `259.0` (`-28.4%` lower mean demand)
- Figures: `reports/figures/04_seasonal_demand.png`, `reports/figures/05_holiday_vs_non_holiday.png`

### 1.5 Weather Relationships
- **Temperature:** Strongest single numeric linear driver (`r = 0.5386` all hours; `r = 0.5627` operational hours).
- **Humidity:** Negative relationship (`r = -0.2037` all hours; `r = -0.2062` cleaned operational hours).
- **Rainfall:** `516` rainy operational hours averaged **`167.3` bikes/hr** vs **`765.6` bikes/hr** when dry (`-78.1%`).
- **Snowfall:** `443` snowy operational hours averaged **`185.1` bikes/hr** vs **`759.2` bikes/hr** with no snow (`-75.6%`).
- Figures: `reports/figures/06_temperature_vs_demand.png`, `reports/figures/07_humidity_vs_demand.png`, `reports/figures/08_precipitation_effects.png`

### 1.6 Correlations & Multicollinearity
Pearson correlations with `Rented Bike Count` (all hours, cleaned dataset):
- `Temperature(°C)`: `+0.5386`
- `Hour`: `+0.4103`
- `Dew point temperature(°C)`: `+0.3798`
- `Solar Radiation (MJ/m2)`: `+0.2618`
- `Visibility (10m)`: `+0.1993`
- `Wind speed (m/s)`: `+0.1211`
- `Rainfall(mm)`: `-0.1231`
- `Snowfall (cm)`: `-0.1418`
- `Humidity(%)`: `-0.2037`

**Notable collinearity:** `Temperature(°C)` and `Dew point temperature(°C)` correlate strongly (`r = 0.9128`), which should be monitored for **Linear Regression** stability in Stage 3.  
Figure: `reports/figures/09_correlation_heatmap.png`

---

## 2. Anomaly, Outlier & Non-Functioning Day Investigation

### 2.1 IQR Outliers (Retained)
- `Rented Bike Count`: `158` high-demand hours above `2,376.62` (real peak summer/autumn commute hours).
- `Wind speed (m/s)`: `161` hours above `4.40 m/s`.
- `Solar Radiation (MJ/m2)`: `641` hours above `2.33 MJ/m2`.
- `Rainfall(mm)`: `528` non-zero hours (IQR = 0 due to zero inflation).
- `Snowfall (cm)`: `443` non-zero hours (IQR = 0 due to zero inflation).
- **Decision:** All legitimate extreme weather and demand observations were **retained** (`0` rows dropped).
- Figure: `reports/figures/10_outliers_boxplots.png`

### 2.2 The 17 Zero-Humidity Records (Repaired, Not Dropped)
- All `17` records with `Humidity(%) == 0` occur in **late May 2018** (`19/05`, `21/05`, `22/05`, `27/05`, `28/05`, hours `02:00–07:00`, Spring, `Functioning Day == 'Yes'`).
- On the other `8,743` valid rows (`Humidity(%) > 0`), the physical **Magnus-Tetens equation** reproduces recorded humidity with:
  - **MAE:** `0.237%` | **RMSE:** `0.805%` | **Within ±2%:** `99.89%`
- Only `10` non-zero rows had `|error| > 2%` (9 had `Dew point temperature(°C) == 0.0` in late May / early June 2018; 1 had `Temperature(°C) == 0.0` on `29/11/2018 18:00`). Those were left untouched and documented.
- **Decision:** Instead of dropping valid rental hours (which had 113–1,502 bikes rented), the 17 zero-humidity readings were repaired **row-wise** using Magnus-Tetens (e.g., `19/05/2018 07:00`: `0% -> 62.5%`, consistent with neighboring hours `70%` and `57%`) and flagged via `Humidity_WasRepaired`.
- Figure: `reports/figures/11_zero_humidity_investigation.png`

### 2.3 Non-Functioning Days (`Functioning Day == 'No'`)
- **Count:** `295` hours (`3.37%` of dataset) across **`13` unique dates** (12 full 24-hour days + 1 partial 7-hour window on `06/10/2018`, hours `0–6`).
- **Season distribution:** `2` days in `Spring` (`11/04/2018`, `10/05/2018` = `48` hours) and `11` dates in `Autumn` (`18/09/2018`–`09/11/2018` = `247` hours, including 1 Holiday on `09/10/2018`).
- **Target behavior:** Every single `Functioning Day == 'No'` row has `Rented Bike Count == 0` (`295/295`), while every single `Functioning Day == 'Yes'` row has `Rented Bike Count > 0` (`8,465/8,465`).
- Figure: `reports/figures/12_non_functioning_days.png`

---

## 3. Preprocessing Pipeline & Chronological Split Design

1. **Date parsing (`src/preprocessing.py`):** Parsed `Date` explicitly with `%d/%m/%Y` and sorted chronologically by `(Date, Hour)`.
2. **Engineered features (all strictly row-wise, zero leakage):**
   - Calendar/time: `Year`, `Month`, `Day`, `DayOfWeek`, `IsWeekend`, `IsRushHour` (weekday hours 07–09 and 17–19)
   - Cyclical encodings: `Hour_sin`, `Hour_cos`, `Month_sin`, `Month_cos`, `DayOfWeek_sin`, `DayOfWeek_cos`
   - Precipitation indicators: `IsRaining`, `IsSnowing`
3. **Sklearn `ColumnTransformer`:**
   - Numeric (`23` features): `SimpleImputer(strategy="median")` + optional `StandardScaler()` (enabled for linear models, optional for tree ensembles)
   - Categorical (`Seasons`, `Holiday`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` with explicit known category lists
   - Total transformed features: **`29`** (verified fitted strictly on `train_operational`: `X_train=(6936, 29)`, `X_test=(1529, 29)`, `0` NaNs)
4. **Leakage guardrail (`verify_target_separation`):** Explicitly blocks `Rented Bike Count`, `DateTime`, `Date_parsed`, `DayName`, `Humidity_WasRepaired`, and `Functioning Day` from entering `MODEL_FEATURES`.

### Chronological 80/20 Day-Aligned Split (`data/processed/`)
| File | Rows | Days | Date Range | Notes |
|---|---:|---:|---|---|
| `seoul_bike_cleaned.csv` | 8,760 | 365 | `2017-12-01` – `2018-11-30` | Full cleaned dataset (`32` cols) |
| `train_full.csv` | 7,008 | 292 | `2017-12-01` – `2018-09-18` | Includes `72` non-functioning rows |
| `test_full.csv` | 1,752 | 73 | `2018-09-19` – `2018-11-30` | Includes `223` non-functioning rows |
| `train_operational.csv` | 6,936 | — | `2017-12-01` – `2018-09-17` | `Functioning Day == 'Yes'` only |
| `test_operational.csv` | 1,529 | — | `2018-09-20` – `2018-11-30` | `Functioning Day == 'Yes'` only |

> **Important split limitation for Stage 3:** Because the dataset spans exactly one year, a pure chronological 80/20 split places **100% of the test set in Autumn** (`1,752` rows; `Autumn` only appears for `432` rows / `18` days in training) and concentrates **`223` of `295` (`75.6%`) non-functioning hours** in the test window. In Stage 3 we should:
> - Train regression models on `train_operational.csv` (using `TimeSeriesSplit` CV within training only for hyperparameter/feature checks) and apply the deterministic rule `prediction = 0` when `Functioning Day == 'No'`.
> - Report both operational test metrics (`test_operational.csv`) and full system metrics (`test_full.csv`), clearly noting the Autumn-only temporal test window limitation.
