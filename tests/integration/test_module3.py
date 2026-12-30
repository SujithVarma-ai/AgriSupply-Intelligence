import pandas as pd

from src.module3.single_risk_predict import (
    load_resources,
    predict_supply_risk
)


def test_supply_risk_prediction_integration():

    # Step 1: Load model and preprocessing resources
    resources = load_resources()

    # Step 2: Load actual processed dataset
    df = pd.read_csv(
        "data/processed/supply_risk_features.csv"
    )

    # Step 3: Select one actual dataset record
    record = df.dropna(
        subset=[
            "state", "district", "crop", "season",
            "crop_year", "area", "production", "yield",
            "previous_yield",
            "production_rolling_mean_prev_3",
            "previous_production",
            "production_growth", "yield_growth"
        ]
    ).iloc[0]

    # Step 4: Pass actual values to prediction function
    result = predict_supply_risk(
        state=record["state"],
        district=record["district"],
        crop=record["crop"],
        season=record["season"],
        crop_year=record["crop_year"],
        area=record["area"],
        production=record["production"],
        yield_value=record["yield"],
        previous_yield=record["previous_yield"],
        production_rolling_mean_prev_3=record[
            "production_rolling_mean_prev_3"
        ],
        previous_production=record["previous_production"],
        production_growth=record["production_growth"],
        yield_growth=record["yield_growth"],
        resources=resources
    )

    # Step 5: Verify prediction
    model, _, _, _, _, label_encoder = resources

    assert isinstance(result, str)
    assert result in [
        str(label) for label in label_encoder.classes_
    ]
