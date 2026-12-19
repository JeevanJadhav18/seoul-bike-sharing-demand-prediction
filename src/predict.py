"""Reusable validation, feature preparation, and inference utilities for Stage 4."""

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATE_COL,
    DEW_POINT_COL,
    FUNCTIONING_DAY_COL,
    HOLIDAY_COL,
    HOUR_COL,
    HUMIDITY_COL,
    MODEL_FEATURES,
    MODELS_DIR,
    RAINFALL_COL,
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
from src.preprocessing import engineer_features, repair_zero_humidity, verify_target_separation

MODEL_PATH = MODELS_DIR / "best_model_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Exact 13 raw input columns required for prediction (target column intentionally excluded)
REQUIRED_INPUT_COLUMNS: List[str] = [
    DATE_COL,
    HOUR_COL,
    TEMPERATURE_COL,
    HUMIDITY_COL,
    WIND_SPEED_COL,
    VISIBILITY_COL,
    DEW_POINT_COL,
    SOLAR_RADIATION_COL,
    RAINFALL_COL,
    SNOWFALL_COL,
    SEASONS_COL,
    HOLIDAY_COL,
    FUNCTIONING_DAY_COL,
]

NUMERIC_INPUT_BOUNDS: Dict[str, Tuple[float, float]] = {
    HOUR_COL: (0, 23),
    TEMPERATURE_COL: (-40.0, 55.0),
    HUMIDITY_COL: (0.0, 100.0),
    WIND_SPEED_COL: (0.0, 40.0),
    VISIBILITY_COL: (0.0, 5000.0),
    DEW_POINT_COL: (-50.0, 45.0),
    SOLAR_RADIATION_COL: (0.0, 10.0),
    RAINFALL_COL: (0.0, 200.0),
    SNOWFALL_COL: (0.0, 100.0),
}


def load_model_pipeline(model_path: Path = MODEL_PATH) -> Any:
    """Load the saved scikit-learn prediction pipeline via Joblib."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {model_path}. "
            "Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def load_model_metadata(metadata_path: Path = METADATA_PATH) -> Dict[str, Any]:
    """Load model metadata JSON generated during Stage 3 training."""
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}.")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def infer_season_from_month(month: int) -> str:
    """Map calendar month (1-12) to meteorological season used in Seoul dataset."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _parse_flexible_date(series: pd.Series) -> pd.Series:
    """Parse DD/MM/YYYY (dataset native) or ISO YYYY-MM-DD dates safely."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)

    # First attempt strict dataset format DD/MM/YYYY
    str_vals = series.astype(str).str.strip()
    parsed = pd.to_datetime(str_vals, format="%d/%m/%Y", errors="coerce")

    # Fallback for ISO YYYY-MM-DD entries (e.g., from date pickers or custom CSVs)
    missing_mask = parsed.isna()
    if missing_mask.any():
        parsed_iso = pd.to_datetime(str_vals[missing_mask], format="%Y-%m-%d", errors="coerce")
        parsed.loc[missing_mask] = parsed_iso

    if parsed.isna().any():
        bad_examples = str_vals[parsed.isna()].unique()[:5].tolist()
        raise ValueError(
            f"Invalid date format detected. Expected DD/MM/YYYY or YYYY-MM-DD. "
            f"Examples: {bad_examples}"
        )
    return parsed


def validate_single_input(record: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Validate a single prediction input dictionary.

    Returns a normalized copy of the record and a list of non-fatal warnings.
    Raises ValueError on missing fields or invalid values.
    """
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in record or record[col] is None]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")

    cleaned = dict(record)
    warnings: List[str] = []

    # Validate date
    date_val = cleaned[DATE_COL]
    if isinstance(date_val, (dt.date, dt.datetime, pd.Timestamp)):
        cleaned[DATE_COL] = date_val.strftime("%d/%m/%Y")
    else:
        parsed = _parse_flexible_date(pd.Series([date_val]))
        cleaned[DATE_COL] = parsed.iloc[0].strftime("%d/%m/%Y")

    # Validate numeric fields and bounds
    for col, (lo, hi) in NUMERIC_INPUT_BOUNDS.items():
        try:
            val = float(cleaned[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be numeric; got {cleaned[col]!r}.") from exc

        if not np.isfinite(val):
            raise ValueError(f"Field '{col}' must be a finite number; got {cleaned[col]!r}.")
        if val < lo or val > hi:
            raise ValueError(f"Field '{col}' must be between {lo} and {hi}; got {val}.")

        cleaned[col] = int(val) if col == HOUR_COL else val

    # Verify Hour is an integer value
    if float(record[HOUR_COL]) != int(float(record[HOUR_COL])):
        raise ValueError(f"Field '{HOUR_COL}' must be a whole number from 0 to 23; got {record[HOUR_COL]!r}.")

    # Validate categorical fields
    cat_checks = [
        (SEASONS_COL, VALID_SEASONS),
        (HOLIDAY_COL, VALID_HOLIDAYS),
        (FUNCTIONING_DAY_COL, VALID_FUNCTIONING_DAYS),
    ]
    for col, allowed in cat_checks:
        val_str = str(cleaned[col]).strip()
        if val_str not in allowed:
            raise ValueError(f"Field '{col}' must be one of {allowed}; got {cleaned[col]!r}.")
        cleaned[col] = val_str

    # Domain advisory checks (warnings, not hard errors)
    if cleaned[DEW_POINT_COL] > cleaned[TEMPERATURE_COL]:
        warnings.append(
            f"Dew point ({cleaned[DEW_POINT_COL]:.1f}°C) exceeds air temperature "
            f"({cleaned[TEMPERATURE_COL]:.1f}°C). Please double-check weather inputs."
        )
    if cleaned[HUMIDITY_COL] == 0:
        warnings.append(
            "Humidity was set to 0%. Following the Stage 2 cleaning pipeline, it will be "
            "estimated from Temperature and Dew point using the Magnus-Tetens equation."
        )
    if cleaned[SEASONS_COL] != "Winter" and cleaned[SNOWFALL_COL] > 0:
        warnings.append(
            f"Snowfall ({cleaned[SNOWFALL_COL]:.1f} cm) entered for {cleaned[SEASONS_COL]}. "
            "The model has seen snowfall mostly in Winter."
        )

    return cleaned, warnings


def prepare_features_for_inference(df_input: pd.DataFrame) -> pd.DataFrame:
    """Transform raw-schema input rows into the exact MODEL_FEATURES DataFrame."""
    verify_target_separation(MODEL_FEATURES)

    work = df_input.copy()
    # Explicitly drop target column if a user uploads a historical labeled CSV
    if TARGET_COL in work.columns:
        work = work.drop(columns=[TARGET_COL])

    # Parse dates flexibly without reordering rows
    parsed_dates = _parse_flexible_date(work[DATE_COL])
    work["Date_parsed"] = parsed_dates
    work["DateTime"] = parsed_dates + pd.to_timedelta(work[HOUR_COL].astype(int), unit="h")

    # Apply the exact same zero-humidity Magnus-Tetens repair used in Stage 2
    work, _ = repair_zero_humidity(work)
    work = engineer_features(work)

    return work[MODEL_FEATURES].copy()


def _clip_non_negative(values: np.ndarray) -> np.ndarray:
    """Clip predicted bike demand counts to valid non-negative numbers."""
    return np.clip(np.asarray(values, dtype=float), 0.0, None)


def predict_single(
    record: Dict[str, Any],
    model: Any = None,
) -> Dict[str, Any]:
    """Validate and predict hourly bike demand for a single input dictionary.

    Applies the deterministic business rule:
      - If Functioning Day == 'No', return 0 directly without calling the model.
      - If Functioning Day == 'Yes', call the saved pipeline and clip >= 0.
    """
    cleaned, warnings = validate_single_input(record)
    if cleaned[FUNCTIONING_DAY_COL] == "No":
        return {
            "predicted_count": 0,
            "raw_prediction": 0.0,
            "functioning_day": "No",
            "rule_applied": "Non-functioning day rule (system closed -> 0 rentals)",
            "warnings": warnings,
            "cleaned_input": cleaned,
        }

    if model is None:
        model = load_model_pipeline()

    input_df = pd.DataFrame([cleaned])
    X = prepare_features_for_inference(input_df)
    raw_pred = float(_clip_non_negative(model.predict(X))[0])
    return {
        "predicted_count": int(round(raw_pred)),
        "raw_prediction": round(raw_pred, 2),
        "functioning_day": "Yes",
        "rule_applied": "Trained Random Forest pipeline (clipped >= 0)",
        "warnings": warnings,
        "cleaned_input": cleaned,
    }


def validate_batch_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Validate an uploaded CSV DataFrame for batch prediction.

    Returns a validated copy (keeping original columns intact) and warnings.
    Raises ValueError with clear user-facing messages on schema or value errors.
    """
    if df is None or df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    # Trim accidental leading/trailing whitespace around column headers
    normalized_cols = [str(c).strip() for c in df.columns]
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in normalized_cols]
    if missing:
        raise ValueError(
            "Uploaded CSV is missing required column(s): "
            + ", ".join(missing)
            + ". Please download the sample template for the exact expected format."
        )

    out = df.copy()
    out.columns = normalized_cols
    warnings: List[str] = []

    if TARGET_COL in out.columns:
        warnings.append(
            f"Column '{TARGET_COL}' was detected in your upload and ignored during prediction "
            "to prevent target leakage."
        )

    # Validate dates
    _parse_flexible_date(out[DATE_COL])

    # Check numeric columns for missing/non-numeric/out-of-range values
    for col, (lo, hi) in NUMERIC_INPUT_BOUNDS.items():
        numeric_series = pd.to_numeric(out[col], errors="coerce")
        if numeric_series.isna().any():
            bad_rows = (out.index[numeric_series.isna()] + 1).tolist()[:5]
            raise ValueError(
                f"Column '{col}' contains missing or non-numeric values (e.g., row(s) {bad_rows})."
            )
        if not np.isfinite(numeric_series.values).all():
            raise ValueError(f"Column '{col}' contains infinite values.")
        out_of_range = (numeric_series < lo) | (numeric_series > hi)
        if out_of_range.any():
            bad_rows = (out.index[out_of_range] + 1).tolist()[:5]
            raise ValueError(
                f"Column '{col}' has values outside [{lo}, {hi}] (e.g., row(s) {bad_rows})."
            )
        if col == HOUR_COL and (numeric_series % 1 != 0).any():
            bad_rows = (out.index[numeric_series % 1 != 0] + 1).tolist()[:5]
            raise ValueError(f"Column '{HOUR_COL}' must contain whole integers 0-23 (e.g., row(s) {bad_rows}).")
        out[col] = numeric_series.astype(int) if col == HOUR_COL else numeric_series.astype(float)

    # Check categorical columns
    for col, allowed in [
        (SEASONS_COL, VALID_SEASONS),
        (HOLIDAY_COL, VALID_HOLIDAYS),
        (FUNCTIONING_DAY_COL, VALID_FUNCTIONING_DAYS),
    ]:
        cleaned_cat = out[col].astype(str).str.strip()
        invalid_mask = ~cleaned_cat.isin(allowed)
        if invalid_mask.any():
            bad_vals = cleaned_cat[invalid_mask].unique()[:5].tolist()
            raise ValueError(
                f"Column '{col}' contains invalid value(s): {bad_vals}. Allowed values: {allowed}."
            )
        out[col] = cleaned_cat

    zero_hum = int((out[HUMIDITY_COL] == 0).sum())
    if zero_hum > 0:
        warnings.append(
            f"{zero_hum} row(s) had Humidity(%) = 0 and were repaired via the Magnus-Tetens equation."
        )

    return out, warnings


def predict_batch(
    df: pd.DataFrame,
    model: Any = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Validate and predict demand for every row of a batch CSV DataFrame.

    Preserves all original columns and appends `Predicted_Bike_Count` and `Prediction_Note`.
    """
    validated, warnings = validate_batch_dataframe(df)
    if model is None:
        model = load_model_pipeline()

    preds = np.zeros(len(validated), dtype=float)
    notes = np.full(len(validated), "Non-functioning day (set to 0)", dtype=object)

    op_mask = (validated[FUNCTIONING_DAY_COL] == "Yes").values
    if op_mask.any():
        X_op = prepare_features_for_inference(validated.loc[op_mask])
        raw_preds = _clip_non_negative(model.predict(X_op))
        preds[op_mask] = raw_preds
        notes[op_mask] = "Predicted by model pipeline"

    result = df.copy()
    result["Predicted_Bike_Count"] = np.round(preds).astype(int)
    result["Predicted_Bike_Count_Exact"] = np.round(preds, 2)
    result["Prediction_Note"] = notes
    return result, warnings


def forecast_24_hours(
    date_value: dt.date | str,
    weather_params: Dict[str, Any],
    model: Any = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Generate scenario-based predictions for all 24 hours (00:00-23:00) of a given date.

    Note: Uses the user-supplied weather scenario across all 24 hours (not live weather data).
    """
    if isinstance(date_value, (dt.date, dt.datetime, pd.Timestamp)):
        date_str = date_value.strftime("%d/%m/%Y")
    else:
        date_str = _parse_flexible_date(pd.Series([date_value])).iloc[0].strftime("%d/%m/%Y")

    rows = []
    for hour in range(24):
        row = {
            DATE_COL: date_str,
            HOUR_COL: hour,
            TEMPERATURE_COL: weather_params[TEMPERATURE_COL],
            HUMIDITY_COL: weather_params[HUMIDITY_COL],
            WIND_SPEED_COL: weather_params[WIND_SPEED_COL],
            VISIBILITY_COL: weather_params[VISIBILITY_COL],
            DEW_POINT_COL: weather_params[DEW_POINT_COL],
            SOLAR_RADIATION_COL: weather_params[SOLAR_RADIATION_COL],
            RAINFALL_COL: weather_params[RAINFALL_COL],
            SNOWFALL_COL: weather_params[SNOWFALL_COL],
            SEASONS_COL: weather_params[SEASONS_COL],
            HOLIDAY_COL: weather_params[HOLIDAY_COL],
            FUNCTIONING_DAY_COL: weather_params[FUNCTIONING_DAY_COL],
        }
        # Validate hour 0 once thoroughly to surface any invalid parameter clearly
        if hour == 0:
            _, warnings = validate_single_input(row)
        rows.append(row)

    scenario_df = pd.DataFrame(rows)
    if model is None:
        model = load_model_pipeline()

    if weather_params[FUNCTIONING_DAY_COL] == "No":
        preds = np.zeros(24, dtype=float)
        note = "Non-functioning day (set to 0)"
    else:
        X = prepare_features_for_inference(scenario_df)
        preds = _clip_non_negative(model.predict(X))
        note = "Scenario prediction"

    parsed_date = _parse_flexible_date(pd.Series([date_str])).iloc[0]
    is_weekend = parsed_date.day_of_week >= 5
    forecast_df = pd.DataFrame(
        {
            "Hour": list(range(24)),
            "Time": [f"{h:02d}:00" for h in range(24)],
            "Predicted_Bike_Count": np.round(preds).astype(int),
            "Predicted_Exact": np.round(preds, 2),
            "Period": [
                "Overnight" if h < 6 else ("Morning Rush" if (not is_weekend and 7 <= h <= 9) else ("Morning" if h < 12 else ("Afternoon" if h < 17 else ("Evening Rush" if (not is_weekend and 17 <= h <= 19) else "Evening"))))
                for h in range(24)
            ],
            "Functioning Day": weather_params[FUNCTIONING_DAY_COL],
            "Note": note,
        }
    )
    return forecast_df, warnings


def build_sample_csv_template() -> str:
    """Return a small, valid sample CSV string matching the required batch upload schema."""
    sample = pd.DataFrame(
        [
            {
                DATE_COL: "15/10/2018",
                HOUR_COL: 8,
                TEMPERATURE_COL: 15.2,
                HUMIDITY_COL: 55,
                WIND_SPEED_COL: 1.4,
                VISIBILITY_COL: 1800,
                DEW_POINT_COL: 6.1,
                SOLAR_RADIATION_COL: 0.45,
                RAINFALL_COL: 0.0,
                SNOWFALL_COL: 0.0,
                SEASONS_COL: "Autumn",
                HOLIDAY_COL: "No Holiday",
                FUNCTIONING_DAY_COL: "Yes",
            },
            {
                DATE_COL: "15/10/2018",
                HOUR_COL: 18,
                TEMPERATURE_COL: 17.5,
                HUMIDITY_COL: 48,
                WIND_SPEED_COL: 1.8,
                VISIBILITY_COL: 2000,
                DEW_POINT_COL: 6.3,
                SOLAR_RADIATION_COL: 0.25,
                RAINFALL_COL: 0.0,
                SNOWFALL_COL: 0.0,
                SEASONS_COL: "Autumn",
                HOLIDAY_COL: "No Holiday",
                FUNCTIONING_DAY_COL: "Yes",
            },
            {
                DATE_COL: "09/10/2018",
                HOUR_COL: 12,
                TEMPERATURE_COL: 16.0,
                HUMIDITY_COL: 52,
                WIND_SPEED_COL: 1.2,
                VISIBILITY_COL: 1900,
                DEW_POINT_COL: 6.0,
                SOLAR_RADIATION_COL: 1.35,
                RAINFALL_COL: 0.0,
                SNOWFALL_COL: 0.0,
                SEASONS_COL: "Autumn",
                HOLIDAY_COL: "Holiday",
                FUNCTIONING_DAY_COL: "No",
            },
        ]
    )
    return sample.to_csv(index=False)
