"""Automated tests for model loading, validation, inference, and forecast logic."""

import datetime as dt
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATE_COL,
    DEW_POINT_COL,
    FUNCTIONING_DAY_COL,
    HOLIDAY_COL,
    HOUR_COL,
    HUMIDITY_COL,
    MODEL_FEATURES,
    RAINFALL_COL,
    SEASONS_COL,
    SNOWFALL_COL,
    SOLAR_RADIATION_COL,
    TARGET_COL,
    TEMPERATURE_COL,
    VISIBILITY_COL,
    WIND_SPEED_COL,
)
from src.predict import (
    REQUIRED_INPUT_COLUMNS,
    build_sample_csv_template,
    forecast_24_hours,
    load_model_metadata,
    load_model_pipeline,
    predict_batch,
    predict_single,
    validate_batch_dataframe,
    validate_single_input,
)
from src.preprocessing import verify_target_separation


@pytest.fixture(scope="module")
def loaded_model():
    return load_model_pipeline()


@pytest.fixture
def valid_record():
    return {
        DATE_COL: "15/10/2018",
        HOUR_COL: 18,
        TEMPERATURE_COL: 16.5,
        HUMIDITY_COL: 55.0,
        WIND_SPEED_COL: 1.5,
        VISIBILITY_COL: 1800.0,
        DEW_POINT_COL: 7.4,
        SOLAR_RADIATION_COL: 0.35,
        RAINFALL_COL: 0.0,
        SNOWFALL_COL: 0.0,
        SEASONS_COL: "Autumn",
        HOLIDAY_COL: "No Holiday",
        FUNCTIONING_DAY_COL: "Yes",
    }


class NegativeStubModel:
    """Stub model that always outputs negative predictions to verify clipping."""

    def predict(self, X):
        return np.full(len(X), -123.45)


class SpyModel:
    """Stub model that records the exact DataFrame columns passed to predict()."""

    def __init__(self):
        self.received_columns = None
        self.called = False

    def predict(self, X):
        self.called = True
        self.received_columns = list(X.columns)
        return np.full(len(X), 500.0)


def test_model_and_metadata_loading(loaded_model):
    metadata = load_model_metadata()
    assert loaded_model is not None
    assert metadata["best_model_name"] == "Random Forest"
    assert metadata["target_transform"] == "raw"
    assert metadata["model_features"] == MODEL_FEATURES
    assert metadata["test_operational_metrics_winner"]["R2"] == pytest.approx(0.6637, abs=1e-4)
    assert metadata["test_operational_metrics_winner"]["MAE"] == pytest.approx(251.2134, abs=1e-3)
    assert metadata["test_operational_metrics_winner"]["RMSE"] == pytest.approx(335.7748, abs=1e-3)


def test_single_prediction_operational(loaded_model, valid_record):
    result = predict_single(valid_record, model=loaded_model)
    assert isinstance(result["predicted_count"], int)
    assert result["predicted_count"] >= 0
    assert result["raw_prediction"] >= 0.0
    assert result["functioning_day"] == "Yes"
    assert result["warnings"] == []


def test_non_functioning_day_returns_zero_without_calling_model(valid_record):
    spy = SpyModel()
    closed = dict(valid_record)
    closed[FUNCTIONING_DAY_COL] = "No"
    result = predict_single(closed, model=spy)
    assert result["predicted_count"] == 0
    assert result["raw_prediction"] == 0.0
    assert result["functioning_day"] == "No"
    assert spy.called is False


def test_negative_prediction_is_clipped_to_zero(valid_record):
    stub = NegativeStubModel()
    single_res = predict_single(valid_record, model=stub)
    assert single_res["predicted_count"] == 0
    assert single_res["raw_prediction"] == 0.0

    batch_df = pd.DataFrame([valid_record])
    batch_res, _ = predict_batch(batch_df, model=stub)
    assert batch_res["Predicted_Bike_Count"].iloc[0] == 0
    assert batch_res["Predicted_Bike_Count_Exact"].iloc[0] == 0.0

    fc_df, _ = forecast_24_hours(dt.date(2018, 10, 15), valid_record, model=stub)
    assert (fc_df["Predicted_Bike_Count"] == 0).all()


def test_pipeline_receives_exact_expected_feature_columns(valid_record):
    spy = SpyModel()
    predict_single(valid_record, model=spy)
    assert spy.called is True
    assert spy.received_columns == MODEL_FEATURES

    batch_df = pd.DataFrame([valid_record, valid_record])
    spy_batch = SpyModel()
    predict_batch(batch_df, model=spy_batch)
    assert spy_batch.received_columns == MODEL_FEATURES

    spy_fc = SpyModel()
    forecast_24_hours("15/10/2018", valid_record, model=spy_fc)
    assert spy_fc.received_columns == MODEL_FEATURES


def test_batch_csv_validation_and_prediction(loaded_model):
    sample_csv = build_sample_csv_template()
    df_sample = pd.read_csv(io.StringIO(sample_csv))
    res, warnings = predict_batch(df_sample, model=loaded_model)

    assert len(res) == len(df_sample)
    assert "Predicted_Bike_Count" in res.columns
    assert "Prediction_Note" in res.columns
    assert (res["Predicted_Bike_Count"] >= 0).all()
    # Row 2 in sample template is Functioning Day == "No"
    closed_rows = res[res[FUNCTIONING_DAY_COL] == "No"]
    assert len(closed_rows) == 1
    assert (closed_rows["Predicted_Bike_Count"] == 0).all()
    # All original columns preserved
    for col in REQUIRED_INPUT_COLUMNS:
        assert col in res.columns
    assert warnings == []


def test_batch_ignores_target_column_if_present(loaded_model):
    df_sample = pd.read_csv(io.StringIO(build_sample_csv_template()))
    df_sample[TARGET_COL] = 9999
    res, warnings = predict_batch(df_sample, model=loaded_model)
    assert len(res) == len(df_sample)
    assert any("ignored" in w.lower() for w in warnings)


def test_batch_validation_errors():
    # Empty DataFrame
    with pytest.raises(ValueError, match="no rows"):
        validate_batch_dataframe(pd.DataFrame())

    # Missing required columns
    df_missing = pd.DataFrame({DATE_COL: ["15/10/2018"], HOUR_COL: [8]})
    with pytest.raises(ValueError, match="missing required column"):
        validate_batch_dataframe(df_missing)

    # Invalid categorical value
    df_bad_cat = pd.read_csv(io.StringIO(build_sample_csv_template()))
    df_bad_cat.loc[0, SEASONS_COL] = "Monsoon"
    with pytest.raises(ValueError, match="invalid value"):
        validate_batch_dataframe(df_bad_cat)

    # Missing numeric value
    df_nan = pd.read_csv(io.StringIO(build_sample_csv_template()))
    df_nan.loc[0, TEMPERATURE_COL] = np.nan
    with pytest.raises(ValueError, match="missing or non-numeric"):
        validate_batch_dataframe(df_nan)

    # Out-of-range numeric value
    df_oob = pd.read_csv(io.StringIO(build_sample_csv_template()))
    df_oob.loc[0, HUMIDITY_COL] = 150
    with pytest.raises(ValueError, match="outside"):
        validate_batch_dataframe(df_oob)


def test_single_input_validation_errors(valid_record):
    # Missing field
    bad = dict(valid_record)
    del bad[TEMPERATURE_COL]
    with pytest.raises(ValueError, match="Missing required"):
        validate_single_input(bad)

    # Invalid date format
    bad = dict(valid_record)
    bad[DATE_COL] = "not-a-date"
    with pytest.raises(ValueError, match="Invalid date format"):
        validate_single_input(bad)

    # Out-of-range hour
    bad = dict(valid_record)
    bad[HOUR_COL] = 24
    with pytest.raises(ValueError, match="between 0 and 23"):
        validate_single_input(bad)

    # Fractional hour
    bad = dict(valid_record)
    bad[HOUR_COL] = 12.5
    with pytest.raises(ValueError, match="whole number"):
        validate_single_input(bad)

    # Negative rainfall
    bad = dict(valid_record)
    bad[RAINFALL_COL] = -1.0
    with pytest.raises(ValueError, match="between 0.0 and 200.0"):
        validate_single_input(bad)

    # Invalid season
    bad = dict(valid_record)
    bad[SEASONS_COL] = "Rainy"
    with pytest.raises(ValueError, match="must be one of"):
        validate_single_input(bad)


def test_zero_humidity_emits_warning_and_succeeds(loaded_model, valid_record):
    rec = dict(valid_record)
    rec[HUMIDITY_COL] = 0.0
    res = predict_single(rec, model=loaded_model)
    assert res["predicted_count"] >= 0
    assert any("Magnus-Tetens" in w for w in res["warnings"])


def test_24_hour_forecast_returns_24_predictions(loaded_model, valid_record):
    fc_df, warnings = forecast_24_hours(dt.date(2018, 10, 15), valid_record, model=loaded_model)
    assert len(fc_df) == 24
    assert list(fc_df["Hour"]) == list(range(24))
    assert (fc_df["Predicted_Bike_Count"] >= 0).all()
    assert warnings == []

    # Closed day returns 24 zeros
    closed = dict(valid_record)
    closed[FUNCTIONING_DAY_COL] = "No"
    fc_closed, _ = forecast_24_hours(dt.date(2018, 10, 9), closed, model=loaded_model)
    assert len(fc_closed) == 24
    assert (fc_closed["Predicted_Bike_Count"] == 0).all()


def test_target_leakage_guardrail():
    with pytest.raises(ValueError, match="data leakage"):
        verify_target_separation(MODEL_FEATURES + [TARGET_COL])
    with pytest.raises(ValueError, match="data leakage"):
        verify_target_separation(MODEL_FEATURES + [FUNCTIONING_DAY_COL])
