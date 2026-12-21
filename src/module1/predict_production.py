
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "module1" / "final_production_model.joblib"

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "crop_production_features.csv"
)


# --------------------------------------------------
# 2. LOAD MODEL AND HISTORICAL DATA
# --------------------------------------------------

print("Loading production prediction model...")

model = joblib.load(MODEL_PATH)

historical_df = pd.read_csv(DATA_PATH)

print("Model and historical data loaded.")


# --------------------------------------------------
# 3. GET USER INPUT
# --------------------------------------------------

print("\n========== CROP PRODUCTION PREDICTION ==========")

state = input("Enter state: ").strip()
district = input("Enter district: ").strip()
crop = input("Enter crop: ").strip()
season = input("Enter season: ").strip()

future_year = int(input("Enter prediction year: "))

area = float(input("Enter cultivated area (hectares): "))

if future_year <= 2015:
    raise ValueError(
        "Enter a year after 2015 for a future prediction."
    )

if area <= 0:
    raise ValueError("Cultivated area must be greater than zero.")


# --------------------------------------------------
# 4. FIND MATCHING HISTORICAL RECORDS
# --------------------------------------------------

def normalize(value):
    return str(value).strip().casefold()


history = historical_df[
    (historical_df["state"].apply(normalize) == normalize(state))
    & (historical_df["district"].apply(normalize) == normalize(district))
    & (historical_df["crop"].apply(normalize) == normalize(crop))
    & (historical_df["season"].apply(normalize) == normalize(season))
].copy()

history = history[
    history["crop_year"] < future_year
]

history = history.sort_values("crop_year")


if history.empty:
    raise ValueError(
        "No historical records found for this state, district, "
        "crop and season combination. Check the input names."
    )


# --------------------------------------------------
# 5. CALCULATE HISTORICAL FEATURES
# --------------------------------------------------

# Get the latest three historical observations
recent_history = history.tail(3)

# Production values
production_values = recent_history["production"].tolist()

# Yield values
if "crop_yield" in recent_history.columns:
    yield_values = recent_history["crop_yield"].tolist()
else:
    yield_values = (
        recent_history["production"] / recent_history["area"]
    ).tolist()


# Latest production
production_lag_1 = production_values[-1]

# Second latest production
production_lag_2 = (
    production_values[-2]
    if len(production_values) >= 2
    else np.nan
)

# Average production from previous three observations
production_rolling_mean = (
    np.mean(production_values)
    if len(production_values) == 3
    else np.nan
)

# Latest yield
yield_lag_1 = yield_values[-1]

# Average yield from previous three observations
yield_rolling_mean = (
    np.mean(yield_values)
    if len(yield_values) == 3
    else np.nan
)

# Year gap between latest observation and prediction year
latest_year = int(recent_history.iloc[-1]["crop_year"])

year_gap = future_year - latest_year


# --------------------------------------------------
# 6. PREPARE MODEL INPUT
# --------------------------------------------------

prediction_input = pd.DataFrame([{
    "crop_year": future_year,
    "area_log1p": np.log1p(area),

    "production_lag_1_observation": production_lag_1,
    "production_lag_2_observation": production_lag_2,
    "production_rolling_mean_3": production_rolling_mean,

    "yield_lag_1_observation": yield_lag_1,
    "yield_rolling_mean_3": yield_rolling_mean,

    "lag_1_year_gap": year_gap,

    "state": state,
    "district": district,
    "season": season,
    "crop": crop
}])


# --------------------------------------------------
# 7. PREDICT PRODUCTION
# --------------------------------------------------

predicted_production = model.predict(prediction_input)[0]


# --------------------------------------------------
# 8. DISPLAY RESULT
# --------------------------------------------------

print("\n========== PREDICTION RESULT ==========")

print(f"State: {state}")
print(f"District: {district}")
print(f"Crop: {crop}")
print(f"Season: {season}")
print(f"Prediction Year: {future_year}")
print(f"Cultivated Area: {area:,.2f} hectares")

print("---------------------------------------")

print(
    f"Predicted Production: "
    f"{predicted_production:,.2f} tonnes"
)

print("=======================================")
