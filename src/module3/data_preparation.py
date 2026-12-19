
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/crop_production_cleaned.csv"
OUTPUT_PATH = ROOT / "data/processed/supply_risk.csv"


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Production dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "state",
        "district",
        "crop",
        "season",
        "crop_year",
        "area",
        "production"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required_columns].copy()

    df["crop_year"] = pd.to_numeric(
        df["crop_year"], errors="coerce"
    )

    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["production"] = pd.to_numeric(
        df["production"], errors="coerce"
    )

    df = df.dropna(
        subset=["crop_year", "area", "production"]
    )

    df = df.sort_values(
        ["state", "district", "crop", "season", "crop_year"]
    ).reset_index(drop=True)

    groups = df.groupby(
        ["state", "district", "crop", "season"],
        sort=False
    )

    # Current yield
    df["yield"] = (
        df["production"] /
        df["area"].replace(0, float("nan"))
    )

    # Previous year's yield
    df["previous_yield"] = groups["yield"].shift(1)

    # Mean production of the previous three observations
    df["production_rolling_mean_prev_3"] = (
        groups["production"].transform(
            lambda s: s.shift(1).rolling(
                window=3,
                min_periods=3
            ).mean()
        )
    )

    # Keep rows with the required historical information
    df = df.dropna(
        subset=[
            "yield",
            "previous_yield",
            "production_rolling_mean_prev_3"
        ]
    )

    output_columns = [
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

    df = df[output_columns]

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("Module 3 dataset created successfully.")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
