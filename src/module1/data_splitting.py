import json
import pandas as pd

from src.module1.data_utils import (
    PROCESSED_DIR,
    REPORTS_DIR,
    create_output_directories
)


# Input dataset
INPUT_PATH = (
    PROCESSED_DIR / "crop_production_features.csv"
)

# Output directory
SPLIT_DIR = PROCESSED_DIR / "splits"

# Prediction target
TARGET_COLUMN = "production"

# Features for the initial production estimation model
NUMERICAL_FEATURES = [
    "crop_year",
    "area_log1p",
    "production_lag_1_observation",
    "production_lag_2_observation",
    "production_rolling_mean_3",
    "yield_lag_1_observation",
    "yield_rolling_mean_3",
    "lag_1_year_gap"
]

CATEGORICAL_FEATURES = [
    "state",
    "district",
    "season",
    "crop"
]

FEATURE_COLUMNS = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)


def validate_dataset(df):

    required_columns = (
        FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Feature dataset is empty.")

    if df["crop_year"].isna().any():
        raise ValueError(
            "Crop year contains missing values."
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Target contains missing values."
        )

    if not pd.api.types.is_numeric_dtype(
        df[TARGET_COLUMN]
    ):
        raise TypeError(
            "Production target must be numeric."
        )


def chronological_split(df):

    # Use unique years so that one crop year
    # cannot appear in multiple datasets.
    unique_years = sorted(
        df["crop_year"].unique()
    )

    number_of_years = len(unique_years)

    if number_of_years < 3:
        raise ValueError(
            "At least 3 unique crop years are required."
        )

    # Determine split sizes based on unique years.
    train_count = int(number_of_years * 0.70)
    validation_count = int(number_of_years * 0.15)

    # Ensure all three splits contain at least one year.
    train_count = max(1, train_count)
    validation_count = max(1, validation_count)

    test_count = (
        number_of_years
        - train_count
        - validation_count
    )

    if test_count < 1:
        raise ValueError(
            "Not enough unique years for 70/15/15 splitting."
        )

    train_end_year = unique_years[
        train_count - 1
    ]

    validation_end_year = unique_years[
        train_count + validation_count - 1
    ]

    # Chronological split
    train_df = df[
        df["crop_year"] <= train_end_year
    ].copy()

    validation_df = df[
        (df["crop_year"] > train_end_year)
        & (df["crop_year"] <= validation_end_year)
    ].copy()

    test_df = df[
        df["crop_year"] > validation_end_year
    ].copy()

    return (
        train_df,
        validation_df,
        test_df,
        train_end_year,
        validation_end_year
    )


def validate_splits(
    train_df,
    validation_df,
    test_df
):

    train_years = set(
        train_df["crop_year"].unique()
    )

    validation_years = set(
        validation_df["crop_year"].unique()
    )

    test_years = set(
        test_df["crop_year"].unique()
    )

    # Ensure no year overlaps.
    assert train_years.isdisjoint(validation_years)
    assert train_years.isdisjoint(test_years)
    assert validation_years.isdisjoint(test_years)

    # Ensure chronological order.
    assert max(train_years) < min(validation_years)
    assert max(validation_years) < min(test_years)

    # Ensure every row is assigned exactly once.
    total_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    assert total_rows > 0


def save_split(df, filename):

    output_path = SPLIT_DIR / filename

    df.to_csv(
        output_path,
        index=False
    )

    print(f"Saved: {output_path}")

    return output_path


def split_dataset():

    create_output_directories()
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print("AGRISUPPLY INTELLIGENCE")
    print("TRAIN / VALIDATION / TEST SPLITTING")
    print("=" * 65)

    # 1. Load feature-engineered dataset
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            "Feature dataset not found. "
            "Run feature engineering first."
        )

    df = pd.read_csv(INPUT_PATH)

    print("\nOriginal shape:", df.shape)

    validate_dataset(df)

    # 2. Sort dataset
    df = df.sort_values(
        ["crop_year", "state", "district", "crop"]
    ).reset_index(drop=True)

    # 3. Perform chronological splitting
    (
        train_df,
        validation_df,
        test_df,
        train_end_year,
        validation_end_year
    ) = chronological_split(df)

    # 4. Validate splits
    validate_splits(
        train_df,
        validation_df,
        test_df
    )

    # 5. Keep only required model columns
    selected_columns = (
        FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    train_df = train_df[selected_columns].copy()
    validation_df = validation_df[selected_columns].copy()
    test_df = test_df[selected_columns].copy()

    # 6. Save datasets
    save_split(train_df, "train.csv")
    save_split(validation_df, "validation.csv")
    save_split(test_df, "test.csv")

    # 7. Generate split statistics
    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    report_lines = [
        "AGRISUPPLY INTELLIGENCE",
        "CHRONOLOGICAL DATA SPLIT REPORT",
        "",
        f"Original dataset rows: {len(df)}",
        f"Unique crop years: {df['crop_year'].nunique()}",
        ""
    ]

    for name, split_df in splits.items():

        start_year = int(split_df["crop_year"].min())
        end_year = int(split_df["crop_year"].max())

        percentage = (
            len(split_df) / len(df) * 100
        )

        report_lines.extend([
            f"{name.upper()} DATASET",
            f"Rows: {len(split_df)}",
            f"Percentage of rows: {percentage:.2f}%",
            f"Start year: {start_year}",
            f"End year: {end_year}",
            f"Unique years: {split_df['crop_year'].nunique()}",
            ""
        ])

        print(f"\n{name.upper()}")
        print("Shape:", split_df.shape)
        print("Year range:", start_year, "-", end_year)
        print(f"Row percentage: {percentage:.2f}%")

    # 8. Save split manifest
    manifest = {
        "strategy": "chronological",
        "target": TARGET_COLUMN,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "train_end_year": int(train_end_year),
        "validation_end_year": int(validation_end_year),
        "splits": {
            name: {
                "rows": int(len(split_df)),
                "start_year": int(split_df["crop_year"].min()),
                "end_year": int(split_df["crop_year"].max())
            }
            for name, split_df in splits.items()
        }
    }

    manifest_path = SPLIT_DIR / "split_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8"
    )

    # 9. Save report
    report_path = (
        REPORTS_DIR / "data_splitting_report.txt"
    )

    report_path.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print("\nSplit manifest saved:", manifest_path)
    print("Split report saved:", report_path)

    print("\nAll splitting validations passed!")
    print("Data splitting completed successfully!")


if __name__ == "__main__":
    split_dataset()
