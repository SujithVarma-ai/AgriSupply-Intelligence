import pytest
import pandas as pd

from src.module2.predict_arrivals import predict_arrivals


@pytest.fixture
def resources():
    # Small sample dataset for testing
    df = pd.DataFrame({
        "Commodity": ["Rice", "Rice", "Rice"],
        "State": ["Telangana", "Telangana", "Telangana"],
        "District": ["Hyderabad", "Hyderabad", "Hyderabad"],
        "Market": ["Market A", "Market A", "Market A"],
        "Reported_Date": pd.to_datetime([
            "2017-06-28",
            "2017-06-29",
            "2017-06-30"
        ]),
        "Arrivals_Tonnes": [100, 120, 110]
    })

    # These tests only exercise validation, not prediction.
    model = None

    return model, df


def test_empty_commodity_validation(resources):
    model, df = resources

    with pytest.raises(ValueError):
        predict_arrivals(
            "", "Telangana", "Hyderabad", "Market A",
            "2017-07-01", model, df
        )


def test_historical_forecast_date_validation(resources):
    model, df = resources

    with pytest.raises(ValueError):
        predict_arrivals(
            "Rice", "Telangana", "Hyderabad", "Market A",
            "2017-06-01", model, df
        )
