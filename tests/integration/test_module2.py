import math
import pandas as pd

from src.module2.predict_arrivals import (
    load_resources,
    predict_arrivals
)


def test_market_arrival_prediction_integration():

    # Step 1: Load actual model and dataset
    model, df = load_resources()

    # Step 2: Find a valid market series
    grouped = df.groupby(
        ["Commodity", "State", "District", "Market"]
    )

    valid_group = next(
        group
        for _, group in grouped
        if len(group) >= 3
    )

    latest_record = valid_group.sort_values(
        "Reported_Date"
    ).iloc[-1]

    commodity = latest_record["Commodity"]
    state = latest_record["State"]
    district = latest_record["District"]
    market = latest_record["Market"]

    forecast_date = (
        pd.to_datetime(latest_record["Reported_Date"])
        + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    # Step 3: Generate prediction
    result = predict_arrivals(
        commodity,
        state,
        district,
        market,
        forecast_date,
        model,
        df
    )

    # Step 4: Verify prediction result
    assert isinstance(result, dict)

    assert result["Commodity"] == commodity
    assert result["State"] == state
    assert result["District"] == district
    assert result["Market"] == market

    assert isinstance(
        result["Predicted_Arrivals_Tonnes"],
        float
    )

    assert math.isfinite(
        result["Predicted_Arrivals_Tonnes"]
    )

    assert result["Predicted_Arrivals_Tonnes"] >= 0
