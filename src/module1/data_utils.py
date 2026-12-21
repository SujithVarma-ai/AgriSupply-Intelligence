from pathlib import Path
import re
import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "crop_production.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "module1"

CLEANED_DATA_PATH = PROCESSED_DIR / "crop_production_cleaned.csv"


# Common column-name variations
COLUMN_ALIASES = {
    "state": [
        "state", "state_name", "statename"
    ],
    "district": [
        "district", "district_name", "districtname"
    ],
    "crop_year": [
        "crop_year", "cropyear", "year", "year_of_crop"
    ],
    "season": [
        "season", "crop_season"
    ],
    "crop": [
        "crop", "crop_name", "cropname"
    ],
    "area": [
        "area", "crop_area", "area_hectare",
        "area_hectares"
    ],
    "production": [
        "production", "crop_production",
        "production_tonnes", "production_tons"
    ]
}


def standardize_column_name(column):
    """Convert column names into lowercase snake_case."""
    column = str(column).strip().lower()
    column = re.sub(r"[^a-z0-9]+", "_", column)
    return column.strip("_")


def standardize_columns(df):
    """Normalize column names and map recognized aliases."""

    df = df.copy()

    df.columns = [
        standardize_column_name(col)
        for col in df.columns
    ]

    rename_map = {}

    for canonical_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename_map[alias] = canonical_name
                break

    df = df.rename(columns=rename_map)

    return df


def validate_required_columns(df):
    """Check whether essential crop dataset columns exist."""

    required_columns = [
        "state",
        "district",
        "crop_year",
        "season",
        "crop",
        "area",
        "production"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}\n"
            "Check the original CSV headers and update "
            "COLUMN_ALIASES if necessary."
        )


def create_output_directories():
    """Create output directories if they do not exist."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
