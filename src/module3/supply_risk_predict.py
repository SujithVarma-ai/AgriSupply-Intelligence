
from pathlib import Path
import argparse
import pickle
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/module3"


# ============================================================
# 2. ANN ARCHITECTURE
# ============================================================

class SupplyRiskANN(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. LOAD PREPROCESSING OBJECTS
# ============================================================

def load_preprocessing():

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    feature_columns = joblib.load(
        MODEL_DIR / "feature_columns.pkl"
    )

    numeric_cols = joblib.load(
        MODEL_DIR / "numeric_columns.pkl"
    )

    categorical_cols = joblib.load(
        MODEL_DIR / "categorical_columns.pkl"
    )

    numeric_medians = joblib.load(
        MODEL_DIR / "numeric_medians.pkl"
    )

    return (
        label_encoder,
        scaler,
        feature_columns,
        numeric_cols,
        categorical_cols,
        numeric_medians
    )


# ============================================================
# 4. PREPROCESS INPUT DATA
# ============================================================

def preprocess_input(input_values, model_name):

    (
        label_encoder,
        scaler,
        feature_columns,
        numeric_cols,
        categorical_cols,
        numeric_medians
    ) = load_preprocessing()

    input_df = pd.DataFrame([input_values])

    # Handle infinite values
    input_df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Handle missing numerical values
    for col in numeric_cols:

        input_df[col] = pd.to_numeric(
            input_df[col],
            errors="coerce"
        )

        input_df[col] = input_df[col].fillna(
            numeric_medians[col]
        )

    # Handle missing categorical values
    for col in categorical_cols:

        input_df[col] = input_df[col].fillna(
            "Unknown"
        )

        input_df[col] = input_df[col].astype(str)

    # One-hot encoding
    input_df = pd.get_dummies(input_df)

    # Align with training feature columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Keep unscaled features for Random Forest
    X_unscaled = input_df.to_numpy(
        dtype=np.float32
    )

    # Scale features for ANN and XGBoost
    X_scaled = scaler.transform(input_df)

    return (
        X_unscaled,
        X_scaled,
        label_encoder
    )


# ============================================================
# 5. PREDICT SUPPLY RISK
# ============================================================

def predict_supply_risk(input_values, model_name="random_forest"):

    model_name = model_name.lower()

    if model_name not in [
        "random_forest",
        "xgboost",
        "ann"
    ]:
        raise ValueError(
            "Invalid model. Choose random_forest, xgboost, or ann."
        )

    # Preprocess input
    (
        X_unscaled,
        X_scaled,
        label_encoder
    ) = preprocess_input(
        input_values,
        model_name
    )

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    if model_name == "random_forest":

        model_path = (
            MODEL_DIR / "supply_risk_random_forest.pkl"
        )

        with open(model_path, "rb") as file:
            model = pickle.load(file)

        prediction = model.predict(
            X_unscaled
        )[0]

        probabilities = model.predict_proba(
            X_unscaled
        )[0]

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    elif model_name == "xgboost":

        model_path = (
            MODEL_DIR / "supply_risk_xgboost.pkl"
        )

        with open(model_path, "rb") as file:
            model = pickle.load(file)

        prediction = model.predict(
            X_scaled
        )[0]

        probabilities = model.predict_proba(
            X_scaled
        )[0]

    # --------------------------------------------------------
    # ANN
    # --------------------------------------------------------

    else:

        model_path = (
            MODEL_DIR / "supply_risk_ann.pth"
        )

        model = SupplyRiskANN(
            X_scaled.shape[1]
        )

        model.load_state_dict(
            torch.load(
                model_path,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()

        X_tensor = torch.tensor(
            X_scaled,
            dtype=torch.float32
        )

        with torch.no_grad():

            outputs = model(X_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            ).numpy()[0]

            prediction = np.argmax(
                probabilities
            )

    # --------------------------------------------------------
    # DECODE PREDICTION
    # --------------------------------------------------------

    prediction = int(prediction)

    predicted_label = label_encoder.inverse_transform(
        [prediction]
    )[0]

    # Convert probabilities into class labels
    class_probabilities = {
        str(label): round(float(probability), 4)
        for label, probability in zip(
            label_encoder.classes_,
            probabilities
        )
    }

    result = {
        "supply_risk": str(predicted_label),
        "model": model_name,
        "class_probabilities": class_probabilities
    }

    return result


# ============================================================
# 6. COMMAND LINE INTERFACE
# ============================================================


def main():

    print("\n" + "=" * 50)
    print("AGRICULTURAL SUPPLY RISK PREDICTION")
    print("=" * 50)

    print("\nEnter Agricultural Details:\n")

    # Categorical inputs
    state = input("Enter State: ")
    district = input("Enter District: ")
    crop = input("Enter Crop: ")
    season = input("Enter Season: ")

    # Numerical inputs
    crop_year = int(input("Enter Crop Year: "))
    area = float(input("Enter Area: "))
    production = float(input("Enter Production: "))
    yield_value = float(input("Enter Yield: "))

    previous_yield = float(
        input("Enter Previous Year Yield: ")
    )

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

    # Prepare input dictionary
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
        "production_rolling_mean_prev_3":
            production_rolling_mean_prev_3,
        "previous_production": previous_production,
        "production_growth": production_growth,
        "yield_growth": yield_growth
    }

    # Select model
    print("\nSelect Model:")
    print("1. Random Forest")
    print("2. XGBoost")
    print("3. ANN")

    choice = input("\nEnter your choice (1-3): ")

    model_options = {
        "1": "random_forest",
        "2": "xgboost",
        "3": "ann"
    }

    if choice not in model_options:
        raise ValueError("Invalid model selection!")

    selected_model = model_options[choice]

    # Generate prediction
    result = predict_supply_risk(
        input_values,
        selected_model
    )

    # Display prediction
    print("\n" + "=" * 50)
    print("SUPPLY RISK PREDICTION RESULT")
    print("=" * 50)

    print("\nSelected Model:", result["model"])

    print("\nPredicted Supply Risk:", result["supply_risk"])

    print("\nSupply Risk Probabilities:")

    for risk in ["Low", "Medium", "High"]:

        probability = result["class_probabilities"].get(
            risk, 0
        )

        print(f"{risk} Risk: {probability * 100:.2f}%")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
