"""Seoul Bike Sharing Demand Prediction — Streamlit Dashboard.

Run locally with:
    streamlit run app.py
"""

import datetime as dt
import io
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLEANED_DATA_PATH,
    DATE_COL,
    DEW_POINT_COL,
    FIGURES_DIR,
    FUNCTIONING_DAY_COL,
    HOLIDAY_COL,
    HOUR_COL,
    HUMIDITY_COL,
    RAINFALL_COL,
    REPORTS_DIR,
    SEASONS_COL,
    SNOWFALL_COL,
    SOLAR_RADIATION_COL,
    TARGET_COL,
    TEMPERATURE_COL,
    VALID_FUNCTIONING_DAYS,
    VALID_HOLIDAYS,
    VALID_SEASONS,
    VISIBILITY_COL,
    WIND_SPEED_COL,
)
from src.predict import (
    REQUIRED_INPUT_COLUMNS,
    build_sample_csv_template,
    forecast_24_hours,
    infer_season_from_month,
    load_model_metadata,
    load_model_pipeline,
    predict_batch,
    predict_single,
)

# ---------------------------------------------------------------------------
# Page configuration & subtle styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Seoul Bike Sharing Demand Prediction",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-box {
        padding: 1.35rem 1.6rem;
        border-radius: 12px;
        border: 1px solid rgba(43, 92, 143, 0.22);
        background: linear-gradient(135deg, rgba(43, 92, 143, 0.08), rgba(46, 139, 87, 0.06));
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
    }
    .hero-box p {
        margin: 0;
        font-size: 1.0rem;
        opacity: 0.9;
    }
    .pred-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #2B5C8F;
        background: rgba(43, 92, 143, 0.08);
        margin: 0.8rem 0;
    }
    .pred-banner.closed {
        border-left-color: #E45756;
        background: rgba(228, 87, 86, 0.09);
    }
    .pred-value {
        font-size: 2.3rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .small-muted {
        font-size: 0.86rem;
        opacity: 0.78;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained Random Forest pipeline...")
def get_model() -> Any:
    return load_model_pipeline()


@st.cache_data(show_spinner=False)
def get_metadata() -> Dict[str, Any]:
    return load_model_metadata()


@st.cache_data(show_spinner=False)
def get_cleaned_data() -> pd.DataFrame:
    df = pd.read_csv(CLEANED_DATA_PATH, encoding="utf-8")
    df["Date_parsed"] = pd.to_datetime(df["Date_parsed"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def get_report_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / filename)


def demand_level_label(count: int) -> str:
    if count == 0:
        return "System Closed / No Rentals"
    if count < 250:
        return "Low Demand"
    if count < 750:
        return "Moderate Demand"
    if count < 1400:
        return "High Demand"
    return "Peak Demand"


def safe_show_image(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart file not found: `{filename}`")


# ---------------------------------------------------------------------------
# Section A: Home / Overview
# ---------------------------------------------------------------------------
def render_home(metadata: Dict[str, Any]) -> None:
    st.markdown(
        """
        <div class="hero-box">
            <h1>🚲 Seoul Bike Sharing Demand Prediction</h1>
            <p>
                Predict hourly public bicycle rental demand in Seoul using calendar, time,
                weather, seasonal, and holiday conditions — built with a leak-free
                Scikit-learn pipeline and verified historical data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test_metrics = metadata["test_operational_metrics_winner"]
    full_metrics = metadata["test_full_system_metrics_winner"]
    cv_metrics = metadata["cv_metrics_winner"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", f"{metadata['best_model_name']} Regressor")
    c2.metric("Test MAE (Autumn 2018)", f"{test_metrics['MAE']:.2f}")
    c3.metric("Test RMSE (Autumn 2018)", f"{test_metrics['RMSE']:.2f}")
    c4.metric("Test R² (Autumn 2018)", f"{test_metrics['R2']:.4f}")

    st.info(
        "**Evaluation Period Notice:** The untouched chronological 80/20 test set covers "
        "**Autumn 2018 only** (`2018-09-20` to `2018-11-30`, `1,529` operational hours). "
        "Model selection was performed strictly using 5-fold `TimeSeriesSplit` CV on the "
        "training set (`CV RMSE = "
        f"{cv_metrics['CV_RMSE_mean']:.2f}`, `CV R² = {cv_metrics['CV_R2_mean']:.4f}`). "
        "When combined with the deterministic rule (`Functioning Day = 'No' → 0`), end-to-end "
        f"evaluation on all `1,752` test hours achieves **MAE {full_metrics['MAE']:.2f}**, "
        f"**RMSE {full_metrics['RMSE']:.2f}**, and **R² {full_metrics['R2']:.4f}**."
    )

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.subheader("Why Predict Hourly Bike Demand?")
        st.write(
            "City bike-sharing operators need accurate hourly demand estimates to:"
        )
        st.markdown(
            "- **Rebalance fleets** before morning (`08:00`) and evening (`18:00`) commute peaks.\n"
            "- **Plan maintenance & staffing** during low-demand overnight hours, rain, or snow.\n"
            "- **Respond to seasonal shifts**, from Winter troughs (`~226` bikes/hr) to Summer peaks (`~1,034` bikes/hr).\n"
            "- **Run scenario planning** across holidays, heatwaves, or precipitation events."
        )
        st.subheader("How Non-Functioning Days Are Handled")
        st.write(
            "In the historical dataset, every single hour where **`Functioning Day = 'No'`** "
            "(`295` rows across `13` dates) had **`0` rentals**, while all `8,465` operational hours "
            "had strictly positive demand. This app therefore returns **`0` directly** when the "
            "system is closed and runs the saved Random Forest pipeline (clipped `>= 0`) when open."
        )

    with col_right:
        st.subheader("Dashboard Navigation")
        st.markdown(
            "| Page | What You Can Do |\n"
            "|---|---|\n"
            "| **Single Prediction** | Enter date, time & weather for one hour |\n"
            "| **24-Hour Forecast** | Scenario-based hourly curve for a full day |\n"
            "| **Batch Prediction** | Upload a CSV and download predictions |\n"
            "| **Demand Analytics** | Explore historical patterns & weather effects |\n"
            "| **Model Performance** | Compare CV vs test metrics & diagnostics |"
        )
        st.subheader("Dataset Snapshot")
        st.markdown(
            "- **Records:** `8,760` hourly rows (`365` days, Dec 2017 – Nov 2018)\n"
            "- **Features used by model:** `25` engineered inputs (`29` after encoding)\n"
            "- **Data cleaning:** `17` zero-humidity sensor dropouts repaired via Magnus-Tetens; `0` rows dropped\n"
            "- **Target leakage:** Strictly prevented (target & `Functioning Day` excluded from model inputs)"
        )


# ---------------------------------------------------------------------------
# Section B: Single Prediction
# ---------------------------------------------------------------------------
def render_single_prediction(model: Any, cleaned_df: pd.DataFrame) -> None:
    st.title("🎯 Single Hourly Demand Prediction")
    st.write(
        "Enter date, time, and weather conditions below to estimate hourly bike rentals in Seoul. "
        "All inputs are validated and passed through the exact feature engineering and saved "
        "preprocessing pipeline used during training."
    )

    with st.form("single_prediction_form"):
        st.subheader("Calendar & Operation")
        c1, c2, c3, c4 = st.columns(4)
        date_input = c1.date_input(
            "Date",
            value=dt.date(2018, 10, 15),
            min_value=dt.date(2017, 1, 1),
            max_value=dt.date(2035, 12, 31),
        )
        hour_input = c2.slider("Hour of Day", min_value=0, max_value=23, value=18)
        default_season = infer_season_from_month(date_input.month)
        season_input = c3.selectbox(
            "Seasons",
            options=VALID_SEASONS,
            index=VALID_SEASONS.index(default_season),
            help="Automatically defaults from the selected month; you may override it.",
        )
        holiday_input = c4.selectbox("Holiday", options=VALID_HOLIDAYS, index=0)

        functioning_input = st.radio(
            "Functioning Day (Is the bike system open?)",
            options=VALID_FUNCTIONING_DAYS,
            horizontal=True,
            index=0,
            help="If 'No', the prediction is deterministically 0 rentals.",
        )

        st.subheader("Weather Conditions")
        w1, w2, w3, w4 = st.columns(4)
        temp_input = w1.number_input("Temperature (°C)", min_value=-40.0, max_value=55.0, value=16.5, step=0.5)
        humidity_input = w2.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=55.0, step=1.0)
        wind_input = w3.number_input("Wind speed (m/s)", min_value=0.0, max_value=40.0, value=1.5, step=0.1)
        vis_input = w4.number_input("Visibility (10m)", min_value=0.0, max_value=5000.0, value=1800.0, step=50.0)

        w5, w6, w7, w8 = st.columns(4)
        dew_input = w5.number_input("Dew point temperature (°C)", min_value=-50.0, max_value=45.0, value=7.4, step=0.5)
        solar_input = w6.number_input("Solar Radiation (MJ/m2)", min_value=0.0, max_value=10.0, value=0.35, step=0.05)
        rain_input = w7.number_input("Rainfall (mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.5)
        snow_input = w8.number_input("Snowfall (cm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)

        submitted = st.form_submit_button("Predict Bike Demand", type="primary")

    if submitted:
        record = {
            DATE_COL: date_input,
            HOUR_COL: hour_input,
            TEMPERATURE_COL: temp_input,
            HUMIDITY_COL: humidity_input,
            WIND_SPEED_COL: wind_input,
            VISIBILITY_COL: vis_input,
            DEW_POINT_COL: dew_input,
            SOLAR_RADIATION_COL: solar_input,
            RAINFALL_COL: rain_input,
            SNOWFALL_COL: snow_input,
            SEASONS_COL: season_input,
            HOLIDAY_COL: holiday_input,
            FUNCTIONING_DAY_COL: functioning_input,
        }
        try:
            with st.spinner("Running prediction pipeline..."):
                result = predict_single(record, model=model)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        for msg in result["warnings"]:
            st.warning(msg)

        pred_int = result["predicted_count"]
        is_closed = result["functioning_day"] == "No"
        css_class = "pred-banner closed" if is_closed else "pred-banner"
        level = demand_level_label(pred_int)

        st.markdown(
            f"""
            <div class="{css_class}">
                <div class="small-muted">Predicted Hourly Demand ({date_input.strftime('%d/%m/%Y')} at {hour_input:02d}:00)</div>
                <div class="pred-value">{pred_int:,} bikes / hour</div>
                <div class="small-muted">Category: <strong>{level}</strong> · Rule: {result['rule_applied']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Contextual comparison against historical operational average for same Season & Hour
        hist = cleaned_df[
            (cleaned_df[FUNCTIONING_DAY_COL] == "Yes")
            & (cleaned_df[SEASONS_COL] == season_input)
            & (cleaned_df[HOUR_COL] == hour_input)
        ][TARGET_COL]
        if not hist.empty:
            m1, m2, m3 = st.columns(3)
            m1.metric("Exact Unrounded Estimate", f"{result['raw_prediction']:.2f}")
            m2.metric(
                f"Hist. Avg ({season_input}, {hour_input:02d}:00)",
                f"{hist.mean():.0f} bikes",
                delta=f"{pred_int - hist.mean():+.0f} vs avg",
            )
            m3.metric(
                f"Hist. Max ({season_input}, {hour_input:02d}:00)",
                f"{hist.max():,} bikes",
            )

        with st.expander("View validated input sent to pipeline"):
            st.json(result["cleaned_input"])


# ---------------------------------------------------------------------------
# Section C: Batch Prediction
# ---------------------------------------------------------------------------
def render_batch_prediction(model: Any) -> None:
    st.title("📂 Batch CSV Prediction")
    st.write(
        "Upload a CSV containing one or more hourly weather records to generate demand predictions "
        "in bulk. Rows with `Functioning Day = 'No'` are automatically assigned `0`. If your CSV "
        "includes `Rented Bike Count`, it is safely ignored during inference."
    )

    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=build_sample_csv_template(),
        file_name="seoul_bike_sample_input.csv",
        mime="text/csv",
    )

    with st.expander("Required Input Columns (13)"):
        st.code("\n".join(REQUIRED_INPUT_COLUMNS), language="text")

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file above to run batch predictions.")
        return

    try:
        # Support UTF-8 and fallback encodings for Seoul CSVs
        raw_bytes = uploaded.getvalue()
        df_upload = None
        last_err = None
        for enc in ("utf-8", "utf-8-sig", "cp949", "latin1"):
            try:
                df_upload = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                break
            except UnicodeDecodeError as exc:
                last_err = exc
        if df_upload is None:
            raise ValueError(f"Could not decode CSV file. Last error: {last_err}")
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    st.write(f"**File loaded:** `{uploaded.name}` — `{len(df_upload):,}` rows × `{df_upload.shape[1]}` columns")

    if st.button("Generate Batch Predictions", type="primary"):
        try:
            with st.spinner("Validating rows and running predictions..."):
                result_df, warnings = predict_batch(df_upload, model=model)
        except ValueError as exc:
            st.error(f"Validation error: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected error during batch prediction: {exc}")
            return

        for msg in warnings:
            st.warning(msg)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows Predicted", f"{len(result_df):,}")
        c2.metric("Non-Functioning (Set to 0)", f"{int((result_df['Prediction_Note'].str.contains('Non-functioning')).sum()):,}")
        c3.metric("Mean Predicted Demand", f"{result_df['Predicted_Bike_Count'].mean():.1f}")
        c4.metric("Total Predicted Rentals", f"{int(result_df['Predicted_Bike_Count'].sum()):,}")

        st.subheader("Prediction Preview (first 50 rows)")
        st.dataframe(result_df.head(50), width="stretch")

        csv_out = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Predictions CSV",
            data=csv_out,
            file_name="seoul_bike_predictions.csv",
            mime="text/csv",
            type="primary",
        )


# ---------------------------------------------------------------------------
# Section D: Demand Analytics
# ---------------------------------------------------------------------------
def render_demand_analytics(cleaned_df: pd.DataFrame) -> None:
    st.title("📊 Demand Analytics & Historical Insights")
    st.write(
        "Explore verified patterns from the cleaned Seoul Bike Sharing dataset "
        "(`8,760` hours, Dec 2017 – Nov 2018; `8,465` operational hours)."
    )

    with st.sidebar:
        st.markdown("---")
        st.subheader("Analytics Filters")
        selected_seasons = st.multiselect(
            "Filter by Season",
            options=VALID_SEASONS,
            default=VALID_SEASONS,
        )
        operational_only = st.checkbox("Operational hours only", value=True)

    if not selected_seasons:
        st.warning("Select at least one season in the sidebar to display analytics.")
        return

    filtered = cleaned_df[cleaned_df[SEASONS_COL].isin(selected_seasons)].copy()
    if operational_only:
        filtered = filtered[filtered[FUNCTIONING_DAY_COL] == "Yes"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Hours", f"{len(filtered):,}")
    k2.metric("Mean Demand / Hr", f"{filtered[TARGET_COL].mean():.1f}")
    k3.metric("Median Demand / Hr", f"{filtered[TARGET_COL].median():.1f}")
    k4.metric("Peak Demand / Hr", f"{filtered[TARGET_COL].max():,}")

    tab_interactive, tab_eda = st.tabs(["Interactive Charts", "Saved EDA Figures"])

    with tab_interactive:
        sns.set_theme(style="whitegrid")
        c1, c2 = st.columns(2)

        # Average demand by hour (Weekday vs Weekend)
        with c1:
            tmp = filtered.copy()
            tmp["DayType"] = np.where(tmp["IsWeekend"] == 1, "Weekend", "Weekday")
            grp = tmp.groupby(["DayType", HOUR_COL])[TARGET_COL].mean().reset_index()
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            sns.lineplot(
                data=grp,
                x=HOUR_COL,
                y=TARGET_COL,
                hue="DayType",
                marker="o",
                palette={"Weekday": "#2B5C8F", "Weekend": "#E45756"},
                ax=ax,
            )
            ax.set_title("Average Demand by Hour: Weekday vs Weekend")
            ax.set_xlabel("Hour of Day")
            ax.set_ylabel("Mean Rented Bikes / Hr")
            ax.set_xticks(range(0, 24, 3))
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        # Demand by season
        with c2:
            order = [s for s in VALID_SEASONS if s in selected_seasons]
            s_grp = filtered.groupby(SEASONS_COL)[TARGET_COL].mean().reindex(order)
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            bars = ax.bar(s_grp.index, s_grp.values, color=["#4C78A8", "#54A24B", "#E45756", "#F58518"][: len(order)])
            ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
            ax.set_title("Mean Hourly Demand by Season")
            ax.set_ylabel("Mean Rented Bikes / Hr")
            ax.set_ylim(0, max(s_grp.max() * 1.18, 10))
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        c3, c4 = st.columns(2)
        # Temperature vs Demand (binned mean)
        with c3:
            tmp = filtered.copy()
            tmp["TempBin"] = pd.cut(tmp[TEMPERATURE_COL], bins=np.arange(-20, 45, 5))
            binned = tmp.groupby("TempBin", observed=True)[TARGET_COL].mean().reset_index()
            binned["mid"] = binned["TempBin"].apply(lambda x: x.mid).astype(float)
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            ax.plot(binned["mid"], binned[TARGET_COL], marker="o", linewidth=2.2, color="#2B5C8F")
            ax.set_title("Temperature vs Mean Bike Demand (5°C Bins)")
            ax.set_xlabel("Temperature (°C)")
            ax.set_ylabel("Mean Rented Bikes / Hr")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        # Monthly demand trends
        with c4:
            tmp = filtered.copy()
            tmp["YearMonth"] = tmp["Date_parsed"].dt.to_period("M").astype(str)
            m_grp = tmp.groupby("YearMonth")[TARGET_COL].mean().reset_index()
            fig, ax = plt.subplots(figsize=(6.5, 4.0))
            bars = ax.bar(m_grp["YearMonth"], m_grp[TARGET_COL], color="#2E8B57", alpha=0.88)
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=7.5)
            ax.set_title("Monthly Mean Hourly Demand")
            ax.set_ylabel("Mean Rented Bikes / Hr")
            ax.tick_params(axis="x", rotation=45)
            ax.set_ylim(0, max(m_grp[TARGET_COL].max() * 1.18, 10))
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        # Rainfall and Snowfall effects
        rain_no = filtered.loc[filtered[RAINFALL_COL] == 0, TARGET_COL].mean()
        rain_yes = filtered.loc[filtered[RAINFALL_COL] > 0, TARGET_COL].mean()
        snow_no = filtered.loc[filtered[SNOWFALL_COL] == 0, TARGET_COL].mean()
        snow_yes = filtered.loc[filtered[SNOWFALL_COL] > 0, TARGET_COL].mean()

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8))
        vals_r = [0 if np.isnan(rain_no) else rain_no, 0 if np.isnan(rain_yes) else rain_yes]
        br = axes[0].bar(["No Rain (0 mm)", "Raining (> 0 mm)"], vals_r, color=["#2E8B57", "#3182BD"])
        axes[0].bar_label(br, fmt="%.0f", padding=3)
        axes[0].set_title("Rainfall Effect on Mean Demand")
        axes[0].set_ylabel("Mean Rented Bikes / Hr")
        axes[0].set_ylim(0, max(max(vals_r) * 1.2, 10))

        vals_s = [0 if np.isnan(snow_no) else snow_no, 0 if np.isnan(snow_yes) else snow_yes]
        bs = axes[1].bar(["No Snow (0 cm)", "Snowing (> 0 cm)"], vals_s, color=["#2E8B57", "#6BAED6"])
        axes[1].bar_label(bs, fmt="%.0f", padding=3)
        axes[1].set_title("Snowfall Effect on Mean Demand")
        axes[1].set_ylim(0, max(max(vals_s) * 1.2, 10))
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_eda:
        st.caption("Pre-generated charts from Stage 2 (`reports/figures/`).")
        safe_show_image("02_hourly_patterns.png", "Hourly Demand: Weekday vs Weekend & Season")
        safe_show_image("03_daily_and_monthly_demand.png", "Daily, Weekly & Monthly Trends (with 80/20 Split Cutoff)")
        safe_show_image("04_seasonal_demand.png", "Seasonal Demand Distribution")
        safe_show_image("06_temperature_vs_demand.png", "Temperature vs Demand")
        safe_show_image("08_precipitation_effects.png", "Rainfall & Snowfall Effects")
        safe_show_image("09_correlation_heatmap.png", "Feature Correlation Heatmap")


# ---------------------------------------------------------------------------
# Section E: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(metadata: Dict[str, Any]) -> None:
    st.title("📈 Model Performance & Evaluation")
    st.write(
        "Comparison of the simple mean baseline, the 5 required regression algorithms, "
        "`log1p` target transform experiments, and time-aware hyperparameter tuning. "
        "**Training cross-validation** and **final untouched test results** are shown separately "
        "to preserve strict evaluation transparency."
    )

    cv_df = get_report_csv("model_comparison_cv.csv")
    test_df = get_report_csv("model_comparison_test.csv")
    log_df = get_report_csv("log1p_experiment_comparison.csv")
    imp_df = get_report_csv("feature_importance.csv")

    winner_test = metadata["test_operational_metrics_winner"]
    winner_cv = metadata["cv_metrics_winner"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Deployed Model (CV Winner)", f"{metadata['best_model_name']} [{metadata['target_transform']}]")
    c2.metric("CV RMSE (Train 5-fold)", f"{winner_cv['CV_RMSE_mean']:.2f}")
    c3.metric("Test RMSE (Autumn 2018)", f"{winner_test['RMSE']:.2f}")
    c4.metric("Test R² (Autumn 2018)", f"{winner_test['R2']:.4f}")

    st.info(
        "**Why Random Forest `[raw]` is saved:** It achieved the lowest **5-fold `TimeSeriesSplit` CV RMSE "
        f"(`{winner_cv['CV_RMSE_mean']:.2f}`)** strictly on `train_operational.csv` without peeking at the test set. "
        "Note that **`HistGradientBoosting [raw]`** achieved a lower error on the untouched Autumn 2018 test set "
        "(RMSE `300.41`, MAE `229.25`, R² `0.7308`), but was not swapped in after inspecting test results."
    )

    tab_test, tab_cv, tab_log, tab_diag = st.tabs(
        ["Final Test Results (Autumn 2018)", "Training CV Results (TimeSeriesSplit)", "log1p Experiment", "Diagnostic Charts"]
    )

    with tab_test:
        st.subheader("Untouched Chronological Test Set (`test_operational.csv`, n = 1,529)")
        st.caption("Evaluation period: 2018-09-20 to 2018-11-30 (Autumn only). Lower MAE/MSE/RMSE and higher R² are better.")
        st.dataframe(test_df, width="stretch", hide_index=True)

        full_m = metadata["test_full_system_metrics_winner"]
        st.markdown(
            f"**Full-System End-to-End Check (`test_full.csv`, n = {full_m['rows_total']}):** "
            f"`{full_m['rows_operational']}` operational hours predicted + `{full_m['rows_non_functioning_zeroed']}` "
            f"non-functioning hours set to `0` → **MAE `{full_m['MAE']:.2f}`**, **RMSE `{full_m['RMSE']:.2f}`**, "
            f"**R² `{full_m['R2']:.4f}`**."
        )

    with tab_cv:
        st.subheader("5-Fold TimeSeriesSplit Cross-Validation (`train_operational.csv`, n = 6,936)")
        st.caption("Computed strictly inside the training period (2017-12-01 to 2018-09-17). Preprocessing was fit inside every fold.")
        st.dataframe(cv_df.round(4), width="stretch", hide_index=True)

    with tab_log:
        st.subheader("Effect of `log1p` Target Transformation (5 Core Models)")
        st.caption("All three ensemble models performed worse with `log1p` on raw-scale RMSE/MAE; `raw` was therefore selected for tuning.")
        st.dataframe(log_df, width="stretch", hide_index=True)

    with tab_diag:
        safe_show_image("13_model_performance_comparison.png", "CV vs Test RMSE, Test MAE, and Test R² Comparison")
        safe_show_image("14_actual_vs_predicted.png", "Actual vs Predicted & Sample 10-Day Overlay (Autumn 2018)")
        safe_show_image("15_residual_analysis.png", "Residual Diagnostics (Mean Residual = +160.5 bikes/hr on Autumn Test)")
        safe_show_image("16_feature_importance.png", "Top 15 Permutation Feature Importances (Computed on Training Set)")
        with st.expander("View Full Feature Importance Table"):
            st.dataframe(imp_df.round(3), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Section F: 24-Hour Forecast
# ---------------------------------------------------------------------------
def render_24h_forecast(model: Any) -> None:
    st.title("🕒 24-Hour Demand Forecast (Scenario-Based)")
    st.warning(
        "**Scenario Disclaimer:** These are **scenario-based predictions** generated using the single "
        "set of weather conditions you supply below across all 24 hours (`00:00`–`23:00`). "
        "They are **not** live or API-sourced hourly weather forecasts."
    )

    with st.form("forecast_24h_form"):
        c1, c2, c3, c4 = st.columns(4)
        f_date = c1.date_input("Forecast Date", value=dt.date(2018, 10, 15))
        default_season = infer_season_from_month(f_date.month)
        f_season = c2.selectbox("Seasons", VALID_SEASONS, index=VALID_SEASONS.index(default_season))
        f_holiday = c3.selectbox("Holiday", VALID_HOLIDAYS, index=0)
        f_func = c4.selectbox("Functioning Day", VALID_FUNCTIONING_DAYS, index=0)

        w1, w2, w3, w4 = st.columns(4)
        f_temp = w1.number_input("Temperature (°C)", -40.0, 55.0, 16.0, 0.5)
        f_hum = w2.number_input("Humidity (%)", 0.0, 100.0, 55.0, 1.0)
        f_wind = w3.number_input("Wind speed (m/s)", 0.0, 40.0, 1.5, 0.1)
        f_vis = w4.number_input("Visibility (10m)", 0.0, 5000.0, 1800.0, 50.0)

        w5, w6, w7, w8 = st.columns(4)
        f_dew = w5.number_input("Dew point temperature (°C)", -50.0, 45.0, 6.9, 0.5)
        f_solar = w6.number_input("Solar Radiation (MJ/m2)", 0.0, 10.0, 0.5, 0.05)
        f_rain = w7.number_input("Rainfall (mm)", 0.0, 200.0, 0.0, 0.5)
        f_snow = w8.number_input("Snowfall (cm)", 0.0, 100.0, 0.0, 0.1)

        run_fc = st.form_submit_button("Generate 24-Hour Forecast", type="primary")

    if not run_fc:
        return

    weather_params = {
        TEMPERATURE_COL: f_temp,
        HUMIDITY_COL: f_hum,
        WIND_SPEED_COL: f_wind,
        VISIBILITY_COL: f_vis,
        DEW_POINT_COL: f_dew,
        SOLAR_RADIATION_COL: f_solar,
        RAINFALL_COL: f_rain,
        SNOWFALL_COL: f_snow,
        SEASONS_COL: f_season,
        HOLIDAY_COL: f_holiday,
        FUNCTIONING_DAY_COL: f_func,
    }

    try:
        with st.spinner("Forecasting all 24 hours..."):
            fc_df, warnings = forecast_24_hours(f_date, weather_params, model=model)
    except Exception as exc:
        st.error(f"Forecast error: {exc}")
        return

    for msg in warnings:
        st.warning(msg)

    peak_row = fc_df.loc[fc_df["Predicted_Bike_Count"].idxmax()]
    low_row = fc_df.loc[fc_df["Predicted_Bike_Count"].idxmin()]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Daily Demand", f"{int(fc_df['Predicted_Bike_Count'].sum()):,} bikes")
    m2.metric("Average Hourly Demand", f"{fc_df['Predicted_Bike_Count'].mean():.0f} bikes/hr")
    m3.metric("Peak Hour", f"{peak_row['Time']} ({peak_row['Predicted_Bike_Count']:,})")
    m4.metric("Lowest Hour", f"{low_row['Time']} ({low_row['Predicted_Bike_Count']:,})")

    fig, ax = plt.subplots(figsize=(12, 4.4))
    sns.set_theme(style="whitegrid")
    ax.plot(fc_df["Hour"], fc_df["Predicted_Bike_Count"], marker="o", linewidth=2.4, color="#2B5C8F", label="Predicted Demand")
    ax.fill_between(fc_df["Hour"], 0, fc_df["Predicted_Bike_Count"], color="#2B5C8F", alpha=0.14)
    if peak_row["Predicted_Bike_Count"] > 0:
        ax.annotate(
            f"Peak: {peak_row['Predicted_Bike_Count']:,}",
            xy=(peak_row["Hour"], peak_row["Predicted_Bike_Count"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color="#E45756",
        )
    ax.set_title(f"24-Hour Scenario Demand Forecast — {f_date.strftime('%A, %d %b %Y')} ({f_season}, {f_holiday})")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Predicted Rented Bikes / Hour")
    ax.set_xticks(range(24))
    ax.set_ylim(0, max(fc_df["Predicted_Bike_Count"].max() * 1.18, 20))
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.subheader("Hourly Forecast Table")
    st.dataframe(fc_df, width="stretch", hide_index=True)

    st.download_button(
        label="⬇️ Download 24-Hour Forecast CSV",
        data=fc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"seoul_bike_forecast_{f_date.strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# App entry point & sidebar navigation
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        model = get_model()
        metadata = get_metadata()
        cleaned_df = get_cleaned_data()
    except Exception as exc:
        st.error(f"Failed to initialize application artifacts: {exc}")
        st.stop()

    st.sidebar.title("🚲 Seoul Bike Demand")
    st.sidebar.caption("Stage 4 · Interactive Prediction Dashboard")

    page = st.sidebar.radio(
        "Navigate",
        options=[
            "Home / Overview",
            "Single Prediction",
            "24-Hour Forecast",
            "Batch Prediction",
            "Demand Analytics",
            "Model Performance",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Model:** `{metadata['best_model_name']} [{metadata['target_transform']}]`\n\n"
        f"**Test R² (Autumn):** `{metadata['test_operational_metrics_winner']['R2']:.4f}`\n\n"
        f"**Test RMSE:** `{metadata['test_operational_metrics_winner']['RMSE']:.2f}`"
    )

    if page == "Home / Overview":
        render_home(metadata)
    elif page == "Single Prediction":
        render_single_prediction(model, cleaned_df)
    elif page == "24-Hour Forecast":
        render_24h_forecast(model)
    elif page == "Batch Prediction":
        render_batch_prediction(model)
    elif page == "Demand Analytics":
        render_demand_analytics(cleaned_df)
    elif page == "Model Performance":
        render_model_performance(metadata)


if __name__ == "__main__":
    main()
