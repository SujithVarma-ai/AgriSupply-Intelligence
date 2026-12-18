from pathlib import Path
import argparse
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/module3/final_supply_risk_model.joblib"


def predict_supply_risk(input_values):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Final model not found. Run model_training.py "
            "and model_evaluation.py first."
        )

    artifacts = joblib.load(MODEL_PATH)

    model = artifacts["model"]
    features = artifacts["features"]

    input_df = pd.DataFrame([input_values])

    missing = set(features) - set(input_df.columns)

    if missing:
        raise ValueError(
            f"Missing required prediction features: {sorted(missing)}"
        )

    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]

    result = {
        "supply_risk": str(prediction),
        "model": artifacts["model_name"]
    }

    if probabilities is not None:
        result["class_probabilities"] = {
            str(label): round(float(probability), 4)
            for label, probability in zip(
                model.classes_, probabilities
            )
        }

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Predict agricultural supply risk."
    )

    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--production", type=float, required=True)
    parser.add_argument("--arrivals", type=float, required=True)
    parser.add_argument("--yield_value", type=float, required=True)
    parser.add_argument("--production_growth", type=float, required=True)
    parser.add_argument("--arrival_growth", type=float, required=True)
    parser.add_argument("--yield_growth", type=float, required=True)
    parser.add_argument("--previous_production", type=float, required=True)
    parser.add_argument("--previous_arrivals", type=float, required=True)
    parser.add_argument("--previous_yield", type=float, required=True)
    parser.add_argument("--production_rolling_3", type=float, required=True)
    parser.add_argument("--arrivals_rolling_3", type=float, required=True)

    args = parser.parse_args()

    input_values = {
        "year": args.year,
        "production": args.production,
        "arrivals_tonnes": args.arrivals,
        "yield": args.yield_value,
        "production_growth": args.production_growth,
        "arrival_growth": args.arrival_growth,
        "yield_growth": args.yield_growth,
        "previous_production": args.previous_production,
        "previous_arrivals": args.previous_arrivals,
        "previous_yield": args.previous_yield,
        "production_rolling_3": args.production_rolling_3,
        "arrivals_rolling_3": args.arrivals_rolling_3
    }

    result = predict_supply_risk(input_values)

    print("\nSupply Risk Prediction")
    print("----------------------")
    print("Predicted risk:", result["supply_risk"])
    print("Model:", result["model"])

    if "class_probabilities" in result:
        print("Class probabilities:", result["class_probabilities"])


if __name__ == "__main__":
    main()