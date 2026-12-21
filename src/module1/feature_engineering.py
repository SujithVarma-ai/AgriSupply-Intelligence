import pandas as pd
import numpy as np

from src.module1.data_utils import (
    CLEANED_DATA_PATH,
    PROCESSED_DIR,
    REPORTS_DIR,
    create_output_directories
)


# Input and output files
FEATURE_DATA_PATH = (
    PROCESSED_DIR / "crop_production_features.csv"
)


# Historical grouping columns
GROUP_COLUMNS = [
    "state",
    "district",
    "crop",
    "season"
]


REQUIRED_COLUMNS = [
    "state",
    "district",
    "crop_year",
    "crop",
    "season",
    "area",
    "production"
]


def validate_dataset(df):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["crop_year"].isna().any():
        raise ValueError("Crop year contains missing values.")

    if df["production"].isna().any():
        raise ValueError("Production target contains missing values.")

    if (df["production"] < 0).any():
        raise ValueError("Negative production values found.")

    if (df["area"].dropna() < 0).any():
        raise ValueError("Negative area values found.")


def engineer_features():

    create_output_directories()

    print("\n" + "=" * 65)
    print("AGRISUPPLY INTELLIGENCE")
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Load cleaned dataset
    # --------------------------------------------------

    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run data cleaning first."
        )

    df = pd.read_csv(CLEANED_DATA_PATH)

    print("\nOriginal dataset shape:", df.shape)

    validate_dataset(df)

    original_rows = len(df)

    # --------------------------------------------------
    # 2. Check duplicate business keys
    # --------------------------------------------------

    business_keys = GROUP_COLUMNS + ["crop_year"]

    duplicate_keys = df.duplicated(
        subset=business_keys,
        keep=False
    )

    duplicate_key_rows = int(duplicate_keys.sum())

    print(
        "\nRows involved in duplicate "
        "district/crop/season/year keys:",
        duplicate_key_rows
    )

    if duplicate_key_rows > 0:

        duplicate_report = (
            df.loc[duplicate_keys]
            .sort_values(business_keys)
        )

        duplicate_path = (
            REPORTS_DIR / "duplicate_business_keys.csv"
        )

        duplicate_report.to_csv(
            duplicate_path,
            index=False
        )

        raise ValueError(
            "Duplicate business keys detected. "
            "They must be investigated before creating "
            "historical features. See: "
            f"{duplicate_path}"
        )

    # --------------------------------------------------
    # 3. Sort historical observations
    # --------------------------------------------------

    df = df.sort_values(
        GROUP_COLUMNS + ["crop_year"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 4. Year-based features
    # --------------------------------------------------

    first_year = int(df["crop_year"].min())

    df["year_index"] = (
        df["crop_year"] - first_year
    )

    # --------------------------------------------------
    # 5. Crop yield
    # --------------------------------------------------

    # This is a descriptive/analytical feature.
    # Do NOT use current crop_yield to predict
    # current production because it contains the target.

    df["crop_yield"] = np.where(
        df["area"] > 0,
        df["production"] / df["area"],
        np.nan
    )

    # --------------------------------------------------
    # 6. Area transformation
    # --------------------------------------------------

    df["area_log1p"] = np.log1p(df["area"])

    # --------------------------------------------------
    # 7. Historical production lags
    # --------------------------------------------------

    grouped = df.groupby(
        GROUP_COLUMNS,
        sort=False
    )

    df["production_lag_1_observation"] = (
        grouped["production"].shift(1)
    )

    df["production_lag_2_observation"] = (
        grouped["production"].shift(2)
    )

    # --------------------------------------------------
    # 8. Historical yield lag
    # --------------------------------------------------

    df["yield_lag_1_observation"] = (
        grouped["crop_yield"].shift(1)
    )

    # --------------------------------------------------
    # 9. Historical rolling averages
    # --------------------------------------------------

    # Shift first so the current year's target
    # cannot enter its own rolling average.

    df["production_rolling_mean_3"] = (
        df.groupby(GROUP_COLUMNS)["production"]
        .transform(
            lambda s: s.shift(1).rolling(
                window=3,
                min_periods=1
            ).mean()
        )
    )

    df["yield_rolling_mean_3"] = (
        df.groupby(GROUP_COLUMNS)["crop_yield"]
        .transform(
            lambda s: s.shift(1).rolling(
                window=3,
                min_periods=1
            ).mean()
        )
    )

    # --------------------------------------------------
    # 10. Historical observation year gap
    # --------------------------------------------------

    previous_observation_year = (
        grouped["crop_year"].shift(1)
    )

    df["lag_1_year_gap"] = (
        df["crop_year"] - previous_observation_year
    )

    # A gap of 2 means the previous available record
    # was two calendar years earlier, not one year earlier.

    # --------------------------------------------------
    # 11. Validate engineered values
    # --------------------------------------------------

    engineered_columns = [
        "crop_yield",
        "area_log1p",
        "production_lag_1_observation",
        "production_lag_2_observation",
        "yield_lag_1_observation",
        "production_rolling_mean_3",
        "yield_rolling_mean_3",
        "lag_1_year_gap"
    ]

    print("\nEngineered features:")
    print(engineered_columns)

    print("\nMissing values in engineered features:")
    print(df[engineered_columns].isnull().sum())

    # --------------------------------------------------
    # 12. Feature leakage warning
    # --------------------------------------------------

    leakage_columns = [
        "production",
        "crop_yield"
    ]

    print("\nTarget / target-derived columns:")
    print(leakage_columns)

    print(
        "Do not use current production or crop_yield "
        "as predictors for current production."
    )

    # --------------------------------------------------
    # 13. Save engineered dataset
    # --------------------------------------------------

    df.to_csv(
        FEATURE_DATA_PATH,
        index=False
    )

    # --------------------------------------------------
    # 14. Generate report
    # --------------------------------------------------

    report = f"""
AGRISUPPLY INTELLIGENCE
FEATURE ENGINEERING REPORT

Input rows: {original_rows}
Output rows: {len(df)}

Input columns: {len(REQUIRED_COLUMNS)}
Output columns: {len(df.columns)}

First crop year: {first_year}
Last crop year: {int(df["crop_year"].max())}

Grouping columns:
{GROUP_COLUMNS}

Engineered features:
{engineered_columns}

Missing engineered values:
{df[engineered_columns].isnull().sum().to_string()}

Feature dataset shape:
{df.shape}

Feature dataset saved at:
{FEATURE_DATA_PATH}

IMPORTANT:
- Current crop_yield is target-derived.
- Current production is the target.
- Historical features use shift before rolling.
- Lag 1 means previous available observation,
  not necessarily previous calendar year.
- Duplicate business keys are not silently aggregated.
"""

    report_path = (
        REPORTS_DIR / "feature_engineering_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\nFeature engineering completed successfully!")


if __name__ == "__main__":
    engineer_features()
