import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# Project paths
ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "module3"


# Load trained Random Forest model
model = joblib.load(
    MODEL_DIR / "supply_risk_random_forest.pkl"
)

# Load preprocessing objects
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
input_df = input_df.replace([np.inf, -np.inf], np.nan)

for col in numeric_columns:
    input_df[col] = pd.to_numeric(
        input_df[col], errors="coerce"
    )

    input_df[col] = input_df[col].fillna(
        numeric_medians[col]
    )

for col in categorical_columns:
    input_df[col] = input_df[col].fillna("Unknown").astype(str)


# One-hot encoding
input_df = pd.get_dummies(input_df)

# Match training features
input_df = input_df.reindex(
    columns=feature_columns,
    fill_value=0
)


# Predict risk
predicted_class = model.predict(input_df)

# Decode predicted class
label_encoder = joblib.load(
    MODEL_DIR / "label_encoder.pkl"
)

predicted_risk = label_encoder.inverse_transform(
    predicted_class
)[0]


# Display only one risk category
print("\n" + "=" * 50)
print("SUPPLY RISK PREDICTION RESULT")
print("=" * 50)

print(f"\nPredicted Supply Risk: {predicted_risk}")

print("\n" + "=" * 50)