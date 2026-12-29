import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# Project paths
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "module3"


# Load trained model and preprocessing resources
def load_resources():

    model = joblib.load(
        MODEL_DIR / "supply_risk_random_forest.pkl"
    )

    feature_columns = joblib.load(
        MODEL_DIR / "feature_columns.pkl"
    )

    numeric_columns = joblib.load(
        MODEL_DIR / "numeric_columns.pkl"
    )

    categorical_columns = joblib.load(
        MODEL_DIR / "categorical_columns.pkl"
    )

    numeric_medians = joblib.load(
        MODEL_DIR / "numeric_medians.pkl"
    )

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
    )

    return (
        model,
        feature_columns,
        numeric_columns,
        categorical_columns,
        numeric_medians,
        label_encoder
    )


# Supply risk prediction

def predict_supply_risk(
    state,
    district,
    crop,
    season,
    crop_year,
    area,
    production,
    yield_value,
    previous_yield,
    production_rolling_mean_prev_3,
    previous_production,
    production_growth,
    yield_growth,
    resources
):

    (
        model,
        feature_columns,
        numeric_columns,
        categorical_columns,
        numeric_medians,
        label_encoder
    ) = resources

    # Validate required categorical inputs
    required_fields = {
        "State": state,
        "District": district,
        "Crop": crop,
        "Season": season
    }

    for field, value in required_fields.items():
        if not str(value).strip():
            raise ValueError(f"{field} cannot be empty.")

    # Validate numerical inputs
    numeric_inputs = {
        "Crop year": crop_year,
        "Area": area,
        "Production": production,
        "Yield": yield_value,
        "Previous yield": previous_yield,
        "Previous production average": production_rolling_mean_prev_3,
        "Previous production": previous_production,
        "Production growth": production_growth,
        "Yield growth": yield_growth
    }

    for field, value in numeric_inputs.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be a valid number.")

        if not np.isfinite(numeric_value):
            raise ValueError(f"{field} must be a finite number.")

    if float(crop_year) <= 0:
        raise ValueError("Crop year must be positive.")

    # Physical quantities cannot be negative
    non_negative_inputs = {
        "Area": area,
        "Production": production,
        "Yield": yield_value,
        "Previous yield": previous_yield,
        "Previous production average": production_rolling_mean_prev_3,
        "Previous production": previous_production
    }

    for field, value in non_negative_inputs.items():
        if float(value) < 0:
            raise ValueError(f"{field} cannot be negative.")

    # Prepare input data
    input_values = {
        "state": state,
        "district": district,
        "crop": crop,
        "season": season,
        "crop_year": crop_year,
        "area": area,
        "production": production,
        "yield": yield_value,
        "previous_yield": previous_yield,
        "production_rolling_mean_prev_3": production_rolling_mean_prev_3,
        "previous_production": previous_production,
        "production_growth": production_growth,
        "yield_growth": yield_growth
    }

    input_df = pd.DataFrame([input_values])

    # Handle missing and infinite values
    input_df = input_df.replace(
        [np.inf, -np.inf], np.nan
    )

    for col in numeric_columns:
        input_df[col] = pd.to_numeric(
            input_df[col], errors="coerce"
        )

        input_df[col] = input_df[col].fillna(
            numeric_medians[col]
        )

    for col in categorical_columns:
        input_df[col] = (
            input_df[col]
            .fillna("Unknown")
            .astype(str)
        )

    # One-hot encoding
    input_df = pd.get_dummies(input_df)

    # Match training features
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict supply risk
    predicted_class = model.predict(input_df.to_numpy())

    predicted_risk = label_encoder.inverse_transform(
        predicted_class
    )[0]

    return str(predicted_risk)

# Original CLI interface
def main():

    print("\n" + "=" * 50)
    print("AGRICULTURAL SUPPLY RISK PREDICTION")
    print("=" * 50)

    print("\nEnter Agricultural Details:\n")

    state = input("Enter State: ").strip()
    district = input("Enter District: ").strip()
    crop = input("Enter Crop: ").strip()
    season = input("Enter Season: ").strip()

    crop_year = int(input("Enter Crop Year: "))
    area = float(input("Enter Area: "))
    production = float(input("Enter Production: "))
    yield_value = float(input("Enter Yield: "))
    previous_yield = float(input("Enter Previous Year Yield: "))

    production_rolling_mean_prev_3 = float(
        input("Enter Previous 3 Observations Production Average: ")
    )

    previous_production = float(
        input("Enter Previous Year Production: ")
    )

    production_growth = float(
        input("Enter Production Growth: ")
    )

    yield_growth = float(
        input("Enter Yield Growth: ")
    )

    resources = load_resources()

    result = predict_supply_risk(
        state,
        district,
        crop,
        season,
        crop_year,
        area,
        production,
        yield_value,
        previous_yield,
        production_rolling_mean_prev_3,
        previous_production,
        production_growth,
        yield_growth,
        resources
    )

    print("\n" + "=" * 50)
    print("SUPPLY RISK PREDICTION RESULT")
    print("=" * 50)

    print(f"\nPredicted Supply Risk: {result}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
