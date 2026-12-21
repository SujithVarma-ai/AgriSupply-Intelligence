from pathlib import Path
import pandas as pd

INPUT_FILE = Path("data/processed/market_arrivals_cleaned.csv")
OUTPUT_DIR = Path("data/processed")

FEATURE_FILE = OUTPUT_DIR / "market_arrivals_features.csv"
SERIES_FILE = OUTPUT_DIR / "market_arrivals_series.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE, parse_dates=["Reported_Date"])

SERIES_KEYS = ["Commodity", "State", "District", "Market"]

# Aggregate different varieties for the same market/date
df = (
    df.groupby(SERIES_KEYS + ["Reported_Date"], as_index=False)
    .agg(
        Arrivals_Tonnes=("Arrivals_Tonnes", "sum")
    )
)

df = df.sort_values(SERIES_KEYS + ["Reported_Date"])

# Date-based features
df["Year"] = df["Reported_Date"].dt.year
df["Month"] = df["Reported_Date"].dt.month
df["Day"] = df["Reported_Date"].dt.day
df["DayOfWeek"] = df["Reported_Date"].dt.dayofweek
df["DayOfYear"] = df["Reported_Date"].dt.dayofyear

grouped = df.groupby(SERIES_KEYS)["Arrivals_Tonnes"]

# Previous reported arrival values
df["Lag_1"] = grouped.shift(1)
df["Lag_2"] = grouped.shift(2)
df["Lag_3"] = grouped.shift(3)

# Rolling average of previous 3 observations
df["Rolling_Mean_3"] = (
    df.groupby(SERIES_KEYS)["Arrivals_Tonnes"]
    .transform(lambda x: x.shift(1).rolling(3).mean())
)

df.to_csv(SERIES_FILE, index=False)

# Remove records without sufficient historical information
features = df.dropna(
    subset=["Lag_1", "Lag_2", "Lag_3", "Rolling_Mean_3"]
).copy()

features.to_csv(FEATURE_FILE, index=False)

print("FEATURE ENGINEERING COMPLETED")
print("Aggregated records:", len(df))
print("Usable feature records:", len(features))
print("Saved to:", FEATURE_FILE)
