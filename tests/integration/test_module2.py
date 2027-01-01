import math
import joblib
import pandas as pd

from src.module2.predict_arrivals import (
    MODEL_FILE,
    predict_arrivals
)


def test_market_arrival_prediction_integration():

    # Step 1: Load the actual trained CatBoost model
    model = joblib.load(MODEL_FILE)

    # Step 2: Create representative historical market data
    df = pd.DataFrame({
        "Commodity": ["Rice", "Rice", "Rice"],
        "State": ["Telangana", "Telangana", "Telangana"],
        "District": ["Hyderabad", "Hyderabad", "Hyderabad"],
        "Market": ["Market A", "Market A", "Market A"],
        "Reported_Date": pd.to_datetime([
            "2026-12-28",
            "2026-12-29",
            "2026-12-30"
        ]),
        "Arrivals_Tonnes": [100.0, 120.0, 110.0]
    })

    # Step 3: Generate prediction
    result = predict_arrivals(
        "Rice",
        "Telangana",
        "Hyderabad",
        "Market A",
        "2026-12-31",
        model,
        df
    )

    # Step 4: Verify prediction result
    assert isinstance(result, dict)

    assert result["Commodity"] == "Rice"
    assert result["State"] == "Telangana"
    assert result["District"] == "Hyderabad"
    assert result["Market"] == "Market A"

    assert isinstance(
        result["Predicted_Arrivals_Tonnes"],
        float
    )

    assert math.isfinite(
        result["Predicted_Arrivals_Tonnes"]
    )

    assert result["Predicted_Arrivals_Tonnes"] >= 0
