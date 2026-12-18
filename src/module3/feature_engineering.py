from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/module3/supply_risk.csv"
OUTPUT_PATH = ROOT / "data/processed/module3/supply_risk_features.csv"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            "Run data_preparation.py before feature engineering."
        )

    df = pd.read_csv(INPUT_PATH)

    df = df.sort_values(
        ["state", "district", "commodity", "year"]
    ).copy()

    group_cols = ["state", "district", "commodity"]
    grouped = df.groupby(group_cols, sort=False)

    # Historical features: current and past information only.
    df["production_growth"] = grouped["production"].pct_change()
    df["arrival_growth"] = grouped["arrivals_tonnes"].pct_change()
    df["yield_growth"] = grouped["yield"].pct_change()

    df["previous_production"] = grouped["production"].shift(1)
    df["previous_arrivals"] = grouped["arrivals_tonnes"].shift(1)
    df["previous_yield"] = grouped["yield"].shift(1)

    # Rolling averages exclude the current year.
    df["production_rolling_3"] = grouped["production"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).mean()
    )

    df["arrivals_rolling_3"] = grouped["arrivals_tonnes"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).mean()
    )

    # Future values are used ONLY to construct the target label.
    df["next_year"] = grouped["year"].shift(-1)
    df["next_production"] = grouped["production"].shift(-1)
    df["next_arrivals"] = grouped["arrivals_tonnes"].shift(-1)

    # Only label observations with the immediately following year.
    valid_next_year = df["next_year"] == df["year"] + 1

    df["future_production_change"] = (
        df["next_production"] / df["production"].replace(0, pd.NA) - 1
    )

    df["future_arrival_change"] = (
        df["next_arrivals"] /
        df["arrivals_tonnes"].replace(0, pd.NA) - 1
    )

    df.loc[~valid_next_year, [
        "future_production_change",
        "future_arrival_change"
    ]] = pd.NA

    # Positive deterioration means production/arrivals declined.
    production_deterioration = -df["future_production_change"]
    arrival_deterioration = -df["future_arrival_change"]

    df["future_risk_score"] = (
        production_deterioration.rank(pct=True) +
        arrival_deterioration.rank(pct=True)
    ) / 2

    # Both future changes must exist to create a target.
    df = df.dropna(subset=[
        "future_production_change",
        "future_arrival_change",
        "future_risk_score"
    ]).copy()

    if len(df) < 3:
        raise ValueError(
            "Not enough consecutive-year records to create three risk classes."
        )

    # Equal-frequency relative risk categories.
    df["supply_risk"] = pd.qcut(
        df["future_risk_score"].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"]
    )

    # Remove future information from model inputs.
    future_columns = [
        "next_year",
        "next_production",
        "next_arrivals",
        "future_production_change",
        "future_arrival_change",
        "future_risk_score"
    ]

    df = df.drop(columns=future_columns)

    # Keep records with the historical features required for training.
    feature_columns = [
        "production",
        "arrivals_tonnes",
        "yield",
        "production_growth",
        "arrival_growth",
        "yield_growth",
        "previous_production",
        "previous_arrivals",
        "previous_yield",
        "production_rolling_3",
        "arrivals_rolling_3"
    ]

    df = df.dropna(subset=feature_columns)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Feature engineering completed.")
    print("Dataset shape:", df.shape)
    print("\nRisk class distribution:")
    print(df["supply_risk"].value_counts())
    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()