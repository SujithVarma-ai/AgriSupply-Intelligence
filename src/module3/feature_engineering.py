
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/supply_risk.csv"
OUTPUT_PATH = ROOT / "data/processed/supply_risk_features.csv"
THRESHOLD_PATH = ROOT / "data/processed/supply_risk_thresholds.csv"


def main():

    # 1. Load dataset
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "state",
        "district",
        "crop",
        "season",
        "crop_year",
        "area",
        "production",
        "yield",
        "previous_yield",
        "production_rolling_mean_prev_3"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    print("Original dataset shape:", df.shape)

    # 2. Sort historical records
    group_columns = ["state", "district", "crop", "season"]

    df = df.sort_values(
        group_columns + ["crop_year"]
    ).copy()

    grouped = df.groupby(group_columns, sort=False)

    # 3. Create historical features
    previous_year = grouped["crop_year"].shift(1)

    previous_production = grouped["production"].shift(1)
    previous_yield = grouped["yield"].shift(1)

    # Only use previous year's values when years are consecutive
    valid_previous_year = previous_year == df["crop_year"] - 1

    df["previous_production"] = previous_production.where(
        valid_previous_year
    )

    df["previous_yield"] = previous_yield.where(
        valid_previous_year
    )

    # Production growth
    df["production_growth"] = (
        df["production"] / previous_production.replace(0, np.nan) - 1
    )

    df.loc[
        ~valid_previous_year,
        "production_growth"
    ] = np.nan

    # Yield growth
    df["yield_growth"] = (
        df["yield"] / previous_yield.replace(0, np.nan) - 1
    )

    df.loc[
        ~valid_previous_year,
        "yield_growth"
    ] = np.nan

    # 4. Create next-year target information
    grouped = df.groupby(group_columns, sort=False)

    df["next_year"] = grouped["crop_year"].shift(-1)

    df["next_production"] = grouped["production"].shift(-1)

    valid_next_year = df["next_year"] == df["crop_year"] + 1

    # Remove invalid future records and zero/negative production
    df = df[
        valid_next_year
        & (df["production"] > 0)
        & (df["next_production"] >= 0)
    ].copy()

    # 5. Calculate future production change using log difference
    # This reduces extreme percentage changes caused by very small
    # current production values.

    df["future_log_production_change"] = (
        np.log1p(df["next_production"])
        - np.log1p(df["production"])
    )

    # Higher risk score means a larger production decline
    df["risk_score"] = -df["future_log_production_change"]

    # 6. Remove rows without required historical features
    feature_columns = [
        "production",
        "area",
        "yield",
        "previous_yield",
        "production_rolling_mean_prev_3",
        "production_growth",
        "yield_growth",
        "previous_production"
    ]

    df = df.dropna(subset=feature_columns).copy()

    if len(df) == 0:
        raise ValueError("No valid records available after feature engineering.")

    # 7. Determine historical training period
    # Keep this consistent with model_training.py

    years = sorted(df["crop_year"].unique())

    train_end = int(len(years) * 0.70)

    if train_end == 0:
        raise ValueError("Insufficient years for training.")

    train_years = years[:train_end]

    training_data = df[
        df["crop_year"].isin(train_years)
    ].copy()

    print("\nTraining years:", train_years[0], "to", train_years[-1])

    # 8. Calculate global risk thresholds using training data only
    global_low = training_data["risk_score"].quantile(1 / 3)
    global_high = training_data["risk_score"].quantile(2 / 3)

    if global_low >= global_high:
        raise ValueError(
            "Risk scores do not have two distinct global thresholds. "
            "A reliable three-class classification cannot be created "
            "using these thresholds."
        )

    # 9. Calculate crop-season-specific thresholds
    # Groups with fewer than 30 historical observations use global thresholds.

    MIN_GROUP_SIZE = 30

    thresholds = (
        training_data
        .groupby(["crop", "season"])["risk_score"]
        .agg(
            sample_count="count",
            low_threshold=lambda x: x.quantile(1 / 3),
            high_threshold=lambda x: x.quantile(2 / 3)
        )
        .reset_index()
    )

    # Use global thresholds when a group has insufficient data
    thresholds["low_threshold"] = np.where(
        (thresholds["sample_count"] >= MIN_GROUP_SIZE)
        & (thresholds["low_threshold"] < thresholds["high_threshold"]),
        thresholds["low_threshold"],
        global_low
    )

    thresholds["high_threshold"] = np.where(
        (thresholds["sample_count"] >= MIN_GROUP_SIZE)
        & (thresholds["low_threshold"] < thresholds["high_threshold"]),
        thresholds["high_threshold"],
        global_high
    )

    # 10. Apply thresholds to all years
    df = df.merge(
        thresholds[
            ["crop", "season", "low_threshold", "high_threshold"]
        ],
        on=["crop", "season"],
        how="left"
    )

    # If a crop-season group was not present in training,
    # use global thresholds.
    df["low_threshold"] = df["low_threshold"].fillna(global_low)
    df["high_threshold"] = df["high_threshold"].fillna(global_high)

    # 11. Assign supply risk classes
    df["supply_risk"] = np.select(
        [
            df["risk_score"] <= df["low_threshold"],
            df["risk_score"] <= df["high_threshold"]
        ],
        [
            "Low",
            "Medium"
        ],
        default="High"
    )

    # 12. Check training class distribution
    train_labels = df[
        df["crop_year"].isin(train_years)
    ]["supply_risk"]

    print("\nTraining risk distribution:")
    print(train_labels.value_counts())

    if train_labels.nunique() != 3:
        raise ValueError(
            "All three risk classes are not represented in training. "
            "Inspect the risk score distribution and thresholds."
        )

    # 13. Remove future information and intermediate columns
    df = df.drop(columns=[
        "next_year",
        "next_production",
        "future_log_production_change",
        "risk_score",
        "low_threshold",
        "high_threshold"
    ])

    # 14. Save processed dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    # Save thresholds for transparency and reproducibility
    thresholds.to_csv(THRESHOLD_PATH, index=False)

    print("\nFeature engineering completed.")

    print("Final dataset shape:", df.shape)

    print("\nOverall supply risk distribution:")
    print(df["supply_risk"].value_counts())

    print("\nSupply risk percentages:")
    print(
        (df["supply_risk"].value_counts(normalize=True) * 100).round(2)
    )

    print("\nGlobal risk thresholds:")
    print("Low threshold:", global_low)
    print("High threshold:", global_high)

    print("\nSaved dataset:", OUTPUT_PATH)
    print("Saved thresholds:", THRESHOLD_PATH)


if __name__ == "__main__":
    main()
