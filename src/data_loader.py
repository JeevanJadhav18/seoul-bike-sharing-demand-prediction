"""Data loading and schema validation utilities."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import CSV_ENCODINGS, RAW_COLUMNS, RAW_DATA_PATH


def load_raw_data(path: Path = RAW_DATA_PATH) -> Tuple[pd.DataFrame, str]:
    """Load the raw Seoul Bike Sharing CSV read-only with encoding fallback.

    Parameters
    ----------
    path : Path
        Path to the raw CSV file.

    Returns
    -------
    tuple[pd.DataFrame, str]
        The loaded DataFrame and the encoding used to read it.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    last_error = None
    for enc in CSV_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc)
            validate_raw_schema(df)
            return df, enc
        except UnicodeDecodeError as exc:
            last_error = exc

    raise ValueError(
        f"Failed to decode {path} using encodings {CSV_ENCODINGS}. "
        f"Last error: {last_error}"
    )


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Validate that required raw columns exist and the dataframe is non-empty."""
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def build_data_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Build a structured schema and data-quality overview table."""
    rows = []
    for col in df.columns:
        series = df[col]
        rows.append(
            {
                "Column": col,
                "Dtype": str(series.dtype),
                "Non-Null Count": int(series.notna().sum()),
                "Missing Count": int(series.isna().sum()),
                "Missing (%)": round(float(series.isna().mean() * 100), 2),
                "Unique Values": int(series.nunique()),
                "Sample Values": ", ".join(str(v) for v in series.dropna().unique()[:3]),
            }
        )
    return pd.DataFrame(rows)
