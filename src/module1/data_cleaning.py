import pandas as pd
import numpy as np

from src.module1.data_utils import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    REPORTS_DIR,
    standardize_columns,
    validate_required_columns,
    create_output_directories
)


def clean_dataset():

    create_output_directories()

    print("\n" + "=" * 60)
    print("AGRISUPPLY INTELLIGENCE")
    print("DATA CLEANING PIPELINE")
    print("=" * 60)

    # 1. Load original dataset
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    original_rows = len(df)

    print("\nOriginal shape:", df.shape)

    # 2. Standardize column names
    df = standardize_columns(df)

    # 3. Validate expected columns
    validate_required_columns(df)

    # 4. Normalize text values
    text_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in text_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        df[column] = df[column].replace(
            r"^\s*$",
            pd.NA,
            regex=True
        )

    # 5. Standardize common missing-value markers
    missing_markers = [
        "NA",
        "N/A",
        "NULL",
        "null",
        "None",
        "none",
        "-"
    ]

    for column in text_columns:
        df[column] = df[column].replace(
            missing_markers,
            pd.NA
        )

    # 6. Convert numerical columns
    numeric_columns = [
        "crop_year",
        "area",
        "production"
    ]

    for column in numeric_columns:

        # Remove thousands separators before conversion
        df[column] = (
            df[column]
            .astype("string")
            .str.replace(",", "", regex=False)
        )

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # 7. Generate initial quality statistics
    missing_before = df.isnull().sum()

    duplicates_before = df.duplicated().sum()

    # 8. Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    # 9. Handle invalid negative values
    for column in ["area", "production"]:

        negative_count = (
            df[column] < 0
        ).sum()

        print(
            f"Negative {column} values:",
            negative_count
        )

        df.loc[
            df[column] < 0,
            column
        ] = np.nan

    # 10. Validate crop year
    # Crop years should be whole numbers.
    fractional_years = (
        df["crop_year"].notna() &
        (df["crop_year"] % 1 != 0)
    )

    df.loc[
        fractional_years,
        "crop_year"
    ] = np.nan

    # 11. Remove rows missing essential identifiers
    essential_columns = [
        "state",
        "district",
        "crop_year",
        "season",
        "crop"
    ]

    rows_before_identifiers = len(df)

    df = df.dropna(
        subset=essential_columns
    ).copy()

    removed_identifier_rows = (
        rows_before_identifiers - len(df)
    )

    # 12. Convert crop year to integer
    df["crop_year"] = (
        df["crop_year"].astype("int64")
    )

    # 13. Remove rows without a valid production target
    rows_before_target = len(df)

    df = df.dropna(
        subset=["production"]
    ).copy()

    removed_target_rows = (
        rows_before_target - len(df)
    )

    # 14. Preserve missing area values.
    # We will handle these during preprocessing.
    missing_area_count = df["area"].isna().sum()

    # 15. Final duplicate check
    remaining_duplicates = df.duplicated().sum()

    # 16. Save cleaned dataset
    df.to_csv(
        CLEANED_DATA_PATH,
        index=False
    )

    # 17. Generate cleaning report
    report = f"""
AGRISUPPLY INTELLIGENCE
DATA CLEANING REPORT

Original rows: {original_rows}
Final rows: {len(df)}

Rows removed:
- Exact duplicates: {duplicates_before}
- Missing essential identifiers: {removed_identifier_rows}
- Missing or invalid production target: {removed_target_rows}

Missing values before cleaning:
{missing_before.to_string()}

Remaining duplicates: {remaining_duplicates}

Missing area values preserved: {missing_area_count}

Final dataset shape: {df.shape}

Final data types:
{df.dtypes.to_string()}

Cleaned dataset:
{CLEANED_DATA_PATH}
"""

    report_path = (
        REPORTS_DIR / "data_cleaning_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print(report)

    print("\nCleaning completed successfully!")
    print("Cleaned dataset saved to:")
    print(CLEANED_DATA_PATH)


if __name__ == "__main__":
    clean_dataset()
