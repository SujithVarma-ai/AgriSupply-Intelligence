import pytest

from src.module1.predict_production import (
    load_resources,
    predict_production
)


@pytest.fixture(scope="module")
def resources():
    return load_resources()


def test_empty_state_validation(resources):
    model, historical_df = resources

    with pytest.raises(ValueError):
        predict_production(
            "", "Hyderabad", "Rice", "Kharif",
            2027, 100, model, historical_df
        )


def test_negative_area_validation(resources):
    model, historical_df = resources

    with pytest.raises(ValueError):
        predict_production(
            "Telangana", "Hyderabad", "Rice", "Kharif",
            2027, -100, model, historical_df
        )
