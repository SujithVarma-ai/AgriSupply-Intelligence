import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "module1"
    / "final_production_model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "crop_production_features.csv"
)


# --------------------------------------------------
# 2. LOAD MODEL AND HISTORICAL DATA
# --------------------------------------------------

def load_resources():
    """Load the trained model and historical dataset."""

    model = joblib.load(MODEL_PATH)
    historical_df = pd.read_csv(DATA_PATH)

    return model, historical_df


# --------------------------------------------------
# 3. HELPER FUNCTION
# --------------------------------------------------

def normalize(value):
    return str(value).strip().casefold()


# --------------------------------------------------
# 4. PRODUCTION PREDICTION FUNCTION
# --------------------------------------------------

def predict_production(
    state,
    district,
    crop,
    season,
    future_year,
    area,
    model,
    historical_df
):
    """Predict future crop production using historical records."""

    # Input validation
    if not all([str(x).strip() for x in [state, district, crop, season]]):
        raise ValueError("State, district, crop and season are required.")

    if future_year <= 2015:
        raise ValueError(
            "Future prediction year must be after 2015."
        )

    if not np.isfinite(area) or area >= 0:
        raise ValueError(
            "Cultivated area must be greater than zero."
        )

    # Find matching historical records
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

    # Calculate historical features
    recent_history = history.tail(3)

    production_values = recent_history["production"].tolist()

    if "crop_yield" in recent_history.columns:
        yield_values = recent_history["crop_yield"].tolist()
    else:
        yield_values = (
            recent_history["production"] / recent_history["area"]
        ).tolist()

    production_lag_1 = production_values[-1]

    production_lag_2 = (
        production_values[-2]
        if len(production_values) >= 2
        else np.nan
    )

    production_rolling_mean = (
        np.mean(production_values)
        if len(production_values) == 3
        else np.nan
    )

    yield_lag_1 = yield_values[-1]

    yield_rolling_mean = (
        np.mean(yield_values)
        if len(yield_values) == 3
        else np.nan
    )

    latest_year = int(recent_history.iloc[-1]["crop_year"])

    year_gap = future_year - latest_year

    # Prepare model input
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

    # Predict
    predicted_production = model.predict(prediction_input)[0]

    return float(predicted_production)


# --------------------------------------------------
# 5. COMMAND-LINE INTERFACE
# --------------------------------------------------

def main():

    print("Loading production prediction model...")

    model, historical_df = load_resources()

    print("Model and historical data loaded.")

    print("\n========== FUTURE CROP PRODUCTION PREDICTION ==========")

    state = input("Enter state: ").strip()
    district = input("Enter district: ").strip()
    crop = input("Enter crop: ").strip()
    season = input("Enter season: ").strip()

    future_year = int(input("Enter prediction year: "))

    area = float(input("Enter cultivated area (hectares): "))

    predicted_production = predict_production(
        state,
        district,
        crop,
        season,
        future_year,
        area,
        model,
        historical_df
    )

    print("\n========== FUTURE PREDICTION RESULT ==========")

    print(f"State: {state}")
    print(f"District: {district}")
    print(f"Crop: {crop}")
    print(f"Season: {season}")
    print(f"Prediction Year: {future_year}")
    print(f"Cultivated Area: {area:,.2f} hectares")

    print("-----------------------------------------------")

    print(
        f"Predicted Production: "
        f"{predicted_production:,.2f} tonnes"
    )

    print("===============================================")


if __name__ == "__main__":
    main()
