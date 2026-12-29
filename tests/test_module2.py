
import pytest

from src.module2.predict_arrivals import (
    load_resources,
    predict_arrivals
)


@pytest.fixture(scope="module")
def resources():
    return load_resources()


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
