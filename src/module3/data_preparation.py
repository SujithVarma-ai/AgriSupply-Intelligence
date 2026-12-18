from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

PRODUCTION_PATH = ROOT / "data/processed/crop_production_cleaned.csv"
ARRIVAL_PATH = ROOT / "data/processed/market_arrivals_cleaned.csv"

OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_PATH = OUTPUT_DIR / "supply_risk.csv"


def normalize_name(value):
    if pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(value).lower().strip())


# Explicit aliases only. Add aliases after checking actual dataset values.
CROP_ALIASES = {
    "arhar": "Arhar",
    "arhartur": "Arhar",
    "pigeonpea": "Arhar",
    "tur": "Arhar",

    "blackgram": "Black Gram",
    "urd": "Black Gram",
    "urad": "Black Gram",

    "cowpea": "Cowpea",
    "lobia": "Cowpea",

    "greengram": "Green Gram",
    "moong": "Green Gram",

    "lentil": "Lentil",
    "masoor": "Lentil",

    "maize": "Maize",
    "corn": "Maize",

    "rice": "Rice",
    "paddy": "Rice",

    "soyabean": "Soyabean",
    "soybean": "Soyabean",

    "wheat": "Wheat",
}


def map_commodity(value):
    return CROP_ALIASES.get(normalize_name(value))


def load_production():
    df = pd.read_csv(PRODUCTION_PATH)

    required = {
        "state", "district", "crop_year",
        "season", "crop", "area", "production"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Production dataset missing columns: {missing}")

    df["state_key"] = df["state"].apply(normalize_name)
    df["district_key"] = df["district"].apply(normalize_name)
    df["commodity"] = df["crop"].apply(map_commodity)

    df["year"] = pd.to_numeric(df["crop_year"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["production"] = pd.to_numeric(df["production"], errors="coerce")

    df = df.dropna(
        subset=["year", "area", "production", "commodity"]
    )

    # Aggregate seasons and crops belonging to the same commodity.
    production = (
        df.groupby(
            ["state_key", "district_key", "commodity", "year"],
            as_index=False
        )
        .agg(
            production=("production", "sum"),
            area=("area", "sum")
        )
    )

    production["yield"] = (
        production["production"] /
        production["area"].replace(0, pd.NA)
    )

    print("Production rows after aggregation:", len(production))
    print("Unmapped production crop names:")
    print(
        df.loc[df["commodity"].isna(), "crop"]
        .dropna().unique()[:30]
    )

    return production


def load_arrivals():
    df = pd.read_csv(ARRIVAL_PATH)

    required = {
        "State", "District", "Market",
        "Arrivals_Tonnes", "Reported_Date", "Commodity"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Market-arrival dataset missing columns: {missing}")

    df["state_key"] = df["State"].apply(normalize_name)
    df["district_key"] = df["District"].apply(normalize_name)

    df["commodity"] = df["Commodity"].apply(
        lambda x: CROP_ALIASES.get(normalize_name(x))
    )

    df["Reported_Date"] = pd.to_datetime(
        df["Reported_Date"], errors="coerce"
    )

    df["year"] = df["Reported_Date"].dt.year

    df["Arrivals_Tonnes"] = pd.to_numeric(
        df["Arrivals_Tonnes"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "year", "Arrivals_Tonnes",
            "commodity", "state_key", "district_key"
        ]
    )

    # Market-level daily records become district-level annual totals.
    arrivals = (
        df.groupby(
            ["state_key", "district_key", "commodity", "year"],
            as_index=False
        )
        .agg(
            arrivals_tonnes=("Arrivals_Tonnes", "sum")
        )
    )

    print("Arrival rows after aggregation:", len(arrivals))
    print("Unmapped arrival commodity names:")
    print(
        df.loc[df["commodity"].isna(), "Commodity"]
        .dropna().unique()[:30]
    )

    return arrivals


def main():
    if not PRODUCTION_PATH.exists():
        raise FileNotFoundError(
            f"Production file not found: {PRODUCTION_PATH}"
        )

    if not ARRIVAL_PATH.exists():
        raise FileNotFoundError(
            f"Arrival file not found: {ARRIVAL_PATH}"
        )

    production = load_production()
    arrivals = load_arrivals()

    # Exact state, district, commodity and year match.
    merged = pd.merge(
        production,
        arrivals,
        on=["state_key", "district_key", "commodity", "year"],
        how="inner"
    )

    if merged.empty:
        raise ValueError(
            "No matching records found. Check state/district names, "
            "crop aliases and overlapping years."
        )

    merged = merged.rename(columns={
        "state_key": "state",
        "district_key": "district"
    })

    merged = merged.sort_values(
        ["state", "district", "commodity", "year"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_PATH, index=False)

    print("\nIntegration completed.")
    print("Production records:", len(production))
    print("Arrival records:", len(arrivals))
    print("Matched records:", len(merged))
    print("Years:", sorted(merged["year"].unique()))
    print("Commodities:", sorted(merged["commodity"].unique()))
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()