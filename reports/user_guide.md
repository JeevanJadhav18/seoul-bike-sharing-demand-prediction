# User Guide — Seoul Bike Sharing Demand Prediction Dashboard

This guide explains how to launch and use each page of the **Streamlit** dashboard (`app.py`).

---

## 1. Launching the App

Open PowerShell in `D:\bike-sharing-demand-prediction` and run:

```powershell
.venv\Scripts\streamlit.exe run app.py
```

Your browser will open automatically (or visit `http://localhost:8501`).

---

## 2. Dashboard Pages

Use the **sidebar radio menu** to navigate between the six pages:

### A. Home / Overview
- Summarizes the project goal, selected model (`Random Forest [raw]`), and verified **Autumn 2018** test metrics (`MAE: 251.21`, `RMSE: 335.77`, `R²: 0.6637`).
- Explains the non-functioning day business rule (`Functioning Day = 'No' → 0 rentals`).

### B. Single Prediction
1. Choose **Date**, **Hour (0–23)**, **Seasons**, **Holiday**, and **Functioning Day**.
   - *Tip:* `Seasons` defaults automatically based on the selected month, and you can override it.
2. Enter the 8 weather values (`Temperature`, `Humidity`, `Wind speed`, `Visibility`, `Dew point temperature`, `Solar Radiation`, `Rainfall`, `Snowfall`).
3. Click **Predict Bike Demand**.
4. Review the predicted hourly bike count, demand category (`Low` / `Moderate` / `High` / `Peak`), comparison against the historical average for the same season and hour, and any advisory warnings (for example, if `Dew point > Temperature` or `Humidity = 0`).

### C. 24-Hour Forecast (Scenario-Based)
1. Select a **Forecast Date**, **Seasons**, **Holiday**, **Functioning Day**, and weather conditions.
2. Click **Generate 24-Hour Forecast**.
3. View total daily demand, peak hour, lowest hour, an hourly demand curve, and the full 24-row table.
4. Click **Download 24-Hour Forecast CSV** to save the table.
- **Note:** This tool applies your supplied weather scenario across all 24 hours (`00:00`–`23:00`). It is **not** connected to a live weather feed.

### D. Batch Prediction (CSV Upload)
1. Click **Download Sample CSV Template** to see the exact expected schema (`13` required columns).
2. Upload your `.csv` file (UTF-8, UTF-8-SIG, CP949, and Latin-1 encodings are supported).
3. Click **Generate Batch Predictions**.
   - Missing or invalid columns, non-numeric cells, out-of-range values, or invalid categories produce clear error messages telling you which column/rows to fix.
   - If your CSV includes `Rented Bike Count`, it is safely ignored during prediction.
   - Rows where `Functioning Day = 'No'` are automatically assigned `0`.
4. Click **Download Predictions CSV** to export all original columns plus `Predicted_Bike_Count`, `Predicted_Bike_Count_Exact`, and `Prediction_Note`.

### E. Demand Analytics
- Use the sidebar **Filter by Season** and **Operational hours only** controls.
- **Interactive Charts** tab: Hourly weekday vs weekend demand, seasonal averages, temperature trend, monthly demand, and rainfall/snowfall impact.
- **Saved EDA Figures** tab: Full Stage 2 publication-quality plots from `reports/figures/`.

### F. Model Performance
- **Final Test Results (Autumn 2018):** Untouched chronological test metrics for all models.
- **Training CV Results (`TimeSeriesSplit`):** 5-fold time-aware cross-validation scores computed strictly on `train_operational.csv`.
- **`log1p` Experiment:** Comparison showing why the `raw` target was chosen for ensemble tuning.
- **Diagnostic Charts:** Model comparison, Actual vs Predicted, Residual diagnostics, and Permutation Feature Importance.

---

## 3. Troubleshooting

| Issue | Resolution |
|---|---|
| `Trained model artifact not found` | Confirm `models/best_model_pipeline.joblib` exists (or run `.venv\Scripts\python.exe -m src.train`). |
| `Uploaded CSV is missing required column(s)` | Download the **Sample CSV Template** on the Batch Prediction page and match column names exactly (including units like `Temperature(°C)`). |
| `Invalid date format` | Format dates as `DD/MM/YYYY` (preferred, e.g. `15/10/2018`) or `YYYY-MM-DD`. |
| Port `8501` already in use | Run `.venv\Scripts\streamlit.exe run app.py --server.port 8502`. |
