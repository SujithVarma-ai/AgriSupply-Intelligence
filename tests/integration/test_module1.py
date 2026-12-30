import math

from src.module1.predict_production import (
    load_resources,
    predict_production
)


def test_production_prediction_integration():

    # Step 1: Load actual model and dataset
    model, historical_df = load_resources()

    # Step 2: Group historical records
    grouped = historical_df.groupby(
        ["state", "district", "crop", "season"]
    )

    # Select the first group with at least 3 records
    # and a latest historical year of 2015 or later
    valid_group = next(
        (
            group
            for _, group in grouped
            if len(group) >= 3
            and group["crop_year"].max() >= 2015
        ),
        None
    )

    assert valid_group is not None, (
        "No suitable historical combination found."
    )

    # Step 3: Select the latest record
    latest_record = valid_group.sort_values(
        "crop_year"
    ).iloc[-1]

    state = latest_record["state"]
    district = latest_record["district"]
    crop = latest_record["crop"]
    season = latest_record["season"]

    future_year = int(latest_record["crop_year"]) + 1
    area = float(latest_record["area"])

    # Step 4: Generate prediction
    result = predict_production(
        state,
        district,
        crop,
        season,
        future_year,
        area,
        model,
        historical_df
    )

    # Step 5: Verify prediction
    assert isinstance(result, float)
    assert math.isfinite(result)