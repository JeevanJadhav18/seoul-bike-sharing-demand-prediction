"""Centralized configuration for the Seoul Bike Sharing Demand Prediction project."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA_PATH = DATA_RAW_DIR / "SeoulBikeData.csv"
CLEANED_DATA_PATH = DATA_PROCESSED_DIR / "seoul_bike_cleaned.csv"
TRAIN_FULL_PATH = DATA_PROCESSED_DIR / "train_full.csv"
TEST_FULL_PATH = DATA_PROCESSED_DIR / "test_full.csv"
TRAIN_OPERATIONAL_PATH = DATA_PROCESSED_DIR / "train_operational.csv"
TEST_OPERATIONAL_PATH = DATA_PROCESSED_DIR / "test_operational.csv"

# Column definitions (exact names from data/raw/SeoulBikeData.csv)
DATE_COL = "Date"
DATE_FORMAT = "%d/%m/%Y"
TARGET_COL = "Rented Bike Count"
HOUR_COL = "Hour"
FUNCTIONING_DAY_COL = "Functioning Day"
SEASONS_COL = "Seasons"
HOLIDAY_COL = "Holiday"
TEMPERATURE_COL = "Temperature(°C)"
HUMIDITY_COL = "Humidity(%)"
WIND_SPEED_COL = "Wind speed (m/s)"
VISIBILITY_COL = "Visibility (10m)"
DEW_POINT_COL = "Dew point temperature(°C)"
SOLAR_RADIATION_COL = "Solar Radiation (MJ/m2)"
RAINFALL_COL = "Rainfall(mm)"
SNOWFALL_COL = "Snowfall (cm)"

RAW_COLUMNS = [
    DATE_COL,
    TARGET_COL,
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

NUMERIC_RAW_FEATURES = [
    HOUR_COL,
    TEMPERATURE_COL,
    HUMIDITY_COL,
    WIND_SPEED_COL,
    VISIBILITY_COL,
    DEW_POINT_COL,
    SOLAR_RADIATION_COL,
    RAINFALL_COL,
    SNOWFALL_COL,
]

CATEGORICAL_FEATURES = [
    SEASONS_COL,
    HOLIDAY_COL,
]

# Engineered time and domain features (all strictly row-wise; zero target/temporal leakage)
TIME_FEATURES = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "IsRushHour",
    "Hour_sin",
    "Hour_cos",
    "Month_sin",
    "Month_cos",
    "DayOfWeek_sin",
    "DayOfWeek_cos",
]

DOMAIN_FEATURES = [
    "IsRaining",
    "IsSnowing",
]

# Final model input features for operational-hour regression
MODEL_NUMERIC_FEATURES = NUMERIC_RAW_FEATURES + TIME_FEATURES + DOMAIN_FEATURES
MODEL_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
MODEL_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

# Valid categorical domain values
VALID_SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
VALID_HOLIDAYS = ["No Holiday", "Holiday"]
VALID_FUNCTIONING_DAYS = ["Yes", "No"]

# Split configuration
CHRONOLOGICAL_TEST_SIZE = 0.20
RANDOM_STATE = 42

# Supported fallback encodings for reading SeoulBikeData.csv
CSV_ENCODINGS = ["utf-8", "utf-8-sig", "cp949", "latin1", "cp1252"]
