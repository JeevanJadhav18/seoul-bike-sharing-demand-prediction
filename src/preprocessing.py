"""Data cleaning, feature engineering, chronological splitting, and sklearn preprocessing."""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CHRONOLOGICAL_TEST_SIZE,
    CLEANED_DATA_PATH,
    DATA_PROCESSED_DIR,
    DATE_COL,
    DATE_FORMAT,
    DEW_POINT_COL,
    FUNCTIONING_DAY_COL,
    HOUR_COL,
    HUMIDITY_COL,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    RAINFALL_COL,
    SNOWFALL_COL,
    TARGET_COL,
    TEMPERATURE_COL,
    TEST_FULL_PATH,
    TEST_OPERATIONAL_PATH,
    TRAIN_FULL_PATH,
    TRAIN_OPERATIONAL_PATH,
    VALID_HOLIDAYS,
    VALID_SEASONS,
)


def estimate_relative_humidity_magnus(
    temp_c: pd.Series | np.ndarray,
    dew_point_c: pd.Series | np.ndarray,
) -> np.ndarray:
    """Estimate relative humidity (%) from temperature and dew point using Magnus-Tetens.

    Uses standard coefficients a = 17.625, b = 243.04 °C.
    Strictly row-wise (zero leakage across observations).
    """
    a = 17.625
    b = 243.04
    t = np.asarray(temp_c, dtype=float)
    td = np.asarray(dew_point_c, dtype=float)
    rh = 100.0 * np.exp((a * td) / (b + td) - (a * t) / (b + t))
    return np.clip(rh, 0.0, 100.0)


def parse_and_sort_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse Date using DD/MM/YYYY format and sort chronologically by (Date, Hour)."""
    out = df.copy()
    parsed = pd.to_datetime(out[DATE_COL], format=DATE_FORMAT, errors="raise")
    out["DateTime"] = parsed + pd.to_timedelta(out[HOUR_COL].astype(int), unit="h")
    out["Date_parsed"] = parsed
    out = out.sort_values(["Date_parsed", HOUR_COL]).reset_index(drop=True)
    return out


def repair_zero_humidity(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Repair physically impossible Humidity(%) == 0 records via Magnus-Tetens.

    Adds an indicator column `Humidity_WasRepaired` for full auditability without
    dropping valid demand records.
    """
    out = df.copy()
    zero_mask = out[HUMIDITY_COL] == 0
    repaired_count = int(zero_mask.sum())
    out["Humidity_WasRepaired"] = zero_mask.astype(int)

    if repaired_count > 0:
        rh_est = estimate_relative_humidity_magnus(
            out.loc[zero_mask, TEMPERATURE_COL],
            out.loc[zero_mask, DEW_POINT_COL],
        )
        out[HUMIDITY_COL] = out[HUMIDITY_COL].astype(float)
        out.loc[zero_mask, HUMIDITY_COL] = np.round(rh_est, 1)

    return out, repaired_count


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract row-wise time, cyclical, and precipitation indicator features.

    Every engineered feature uses only information known for the target timestamp
    itself (no rolling target averages, no future rows, no train/test leakage).
    """
    out = df.copy()
    if "Date_parsed" not in out.columns:
        out = parse_and_sort_dates(out)

    dt = out["Date_parsed"]
    out["Year"] = dt.dt.year.astype(int)
    out["Month"] = dt.dt.month.astype(int)
    out["Day"] = dt.dt.day.astype(int)
    out["DayOfWeek"] = dt.dt.day_of_week.astype(int)  # Monday=0, Sunday=6
    out["DayName"] = dt.dt.day_name()
    out["IsWeekend"] = (out["DayOfWeek"] >= 5).astype(int)
    # Morning (07-09) and evening (17-19) weekday commute windows
    out["IsRushHour"] = (
        (out["IsWeekend"] == 0) & (out[HOUR_COL].isin([7, 8, 9, 17, 18, 19]))
    ).astype(int)

    # Cyclical encodings preserve wrap-around continuity (e.g. Hour 23 -> 0)
    out["Hour_sin"] = np.sin(2.0 * np.pi * out[HOUR_COL] / 24.0)
    out["Hour_cos"] = np.cos(2.0 * np.pi * out[HOUR_COL] / 24.0)
    out["Month_sin"] = np.sin(2.0 * np.pi * (out["Month"] - 1) / 12.0)
    out["Month_cos"] = np.cos(2.0 * np.pi * (out["Month"] - 1) / 12.0)
    out["DayOfWeek_sin"] = np.sin(2.0 * np.pi * out["DayOfWeek"] / 7.0)
    out["DayOfWeek_cos"] = np.cos(2.0 * np.pi * out["DayOfWeek"] / 7.0)

    # Binary precipitation indicators (useful given heavy zero-inflation)
    out["IsRaining"] = (out[RAINFALL_COL] > 0).astype(int)
    out["IsSnowing"] = (out[SNOWFALL_COL] > 0).astype(int)

    return out


def clean_and_prepare_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Run the full deterministic, leak-free cleaning and feature engineering pipeline.

    Returns the cleaned DataFrame and a metadata summary of actions performed.
    """
    n_raw = len(df_raw)
    n_dupes = int(df_raw.duplicated().sum())

    df = parse_and_sort_dates(df_raw)
    df, repaired_humidity_count = repair_zero_humidity(df)
    df = engineer_features(df)

    n_non_functioning = int((df[FUNCTIONING_DAY_COL] == "No").sum())
    summary = {
        "raw_rows": n_raw,
        "cleaned_rows": len(df),
        "dropped_rows": n_raw - len(df),
        "duplicate_rows": n_dupes,
        "zero_humidity_repaired": repaired_humidity_count,
        "non_functioning_rows": n_non_functioning,
        "operational_rows": len(df) - n_non_functioning,
        "date_min": str(df["Date_parsed"].min().date()),
        "date_max": str(df["Date_parsed"].max().date()),
    }
    return df, summary


def chronological_split(
    df: pd.DataFrame,
    test_size: float = CHRONOLOGICAL_TEST_SIZE,
    align_to_day: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a chronologically sorted dataframe into train and test sets.

    When `align_to_day=True`, the split boundary is placed between complete days
    so hours from the same calendar date are never split across train and test.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be strictly between 0 and 1.")

    df_sorted = df.sort_values(["Date_parsed", HOUR_COL]).reset_index(drop=True)

    if align_to_day:
        unique_dates = df_sorted["Date_parsed"].drop_duplicates().sort_values().reset_index(drop=True)
        n_train_days = int(round(len(unique_dates) * (1.0 - test_size)))
        cutoff_date = unique_dates.iloc[n_train_days]
        train_df = df_sorted[df_sorted["Date_parsed"] < cutoff_date].reset_index(drop=True)
        test_df = df_sorted[df_sorted["Date_parsed"] >= cutoff_date].reset_index(drop=True)
    else:
        split_idx = int(len(df_sorted) * (1.0 - test_size))
        train_df = df_sorted.iloc[:split_idx].reset_index(drop=True)
        test_df = df_sorted.iloc[split_idx:].reset_index(drop=True)

    return train_df, test_df


def build_preprocessor(
    numeric_features: List[str] | None = None,
    categorical_features: List[str] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer.

    Fitting MUST be performed strictly on the training set to prevent data leakage.
    """
    num_cols = list(numeric_features) if numeric_features is not None else list(MODEL_NUMERIC_FEATURES)
    cat_cols = list(categorical_features) if categorical_features is not None else list(MODEL_CATEGORICAL_FEATURES)

    # Supply known categories for reproducible columns across chronological splits
    known_categories = []
    for col in cat_cols:
        if col == "Seasons":
            known_categories.append(VALID_SEASONS)
        elif col == "Holiday":
            known_categories.append(VALID_HOLIDAYS)
        else:
            known_categories.append("auto")

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=known_categories,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def save_processed_datasets(
    df_cleaned: pd.DataFrame,
    test_size: float = CHRONOLOGICAL_TEST_SIZE,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> Dict[str, Path]:
    """Save full cleaned dataset and chronological train/test splits (full and operational).

    The original raw CSV is never touched.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_full, test_full = chronological_split(df_cleaned, test_size=test_size, align_to_day=True)
    train_op = train_full[train_full[FUNCTIONING_DAY_COL] == "Yes"].reset_index(drop=True)
    test_op = test_full[test_full[FUNCTIONING_DAY_COL] == "Yes"].reset_index(drop=True)

    # Serialize Date_parsed cleanly as YYYY-MM-DD for CSV portability
    def _export(frame: pd.DataFrame, path: Path) -> Path:
        to_save = frame.copy()
        if "Date_parsed" in to_save.columns:
            to_save["Date_parsed"] = to_save["Date_parsed"].dt.strftime("%Y-%m-%d")
        if "DateTime" in to_save.columns:
            to_save["DateTime"] = to_save["DateTime"].dt.strftime("%Y-%m-%d %H:%M:%S")
        to_save.to_csv(path, index=False, encoding="utf-8")
        return path

    paths = {
        "cleaned": _export(df_cleaned, output_dir / CLEANED_DATA_PATH.name),
        "train_full": _export(train_full, output_dir / TRAIN_FULL_PATH.name),
        "test_full": _export(test_full, output_dir / TEST_FULL_PATH.name),
        "train_operational": _export(train_op, output_dir / TRAIN_OPERATIONAL_PATH.name),
        "test_operational": _export(test_op, output_dir / TEST_OPERATIONAL_PATH.name),
    }
    return paths


def safe_expm1(y: np.ndarray) -> np.ndarray:
    """Numerically safe inverse of log1p for TransformedTargetRegressor.

    Lives in `src.preprocessing` so joblib artifacts always deserialize cleanly
    regardless of which script runs training or inference.
    """
    return np.clip(np.expm1(np.clip(y, -10.0, 12.0)), 0.0, None)


def verify_target_separation(features: List[str]) -> None:
    """Guardrail ensuring target or post-outcome fields never enter model features."""
    forbidden = {TARGET_COL, "DateTime", "Date_parsed", "DayName", "Humidity_WasRepaired", FUNCTIONING_DAY_COL}
    leaked = set(features).intersection(forbidden)
    if leaked:
        raise ValueError(f"Potential data leakage detected in feature list: {sorted(leaked)}")
