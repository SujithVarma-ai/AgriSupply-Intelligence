import pytest

from src.module3.single_risk_predict import (
    load_resources,
    predict_supply_risk
)


@pytest.fixture(scope="module")
def resources():
    return load_resources()


def predict(resources, state="Telangana", district="Hyderabad",
            crop="Rice", season="Kharif", area=100,
            production=200):

    return predict_supply_risk(
        state, district, crop, season,
        2027, area, production,
        2.0, 1.8, 1.9,
        180, 0.1, 0.05,
        resources
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("state", ""),
        ("district", ""),
        ("crop", ""),
        ("season", "")
    ]
)
def test_empty_categorical_validation(resources, field, value):

    inputs = {
        "state": "Telangana",
        "district": "Hyderabad",
        "crop": "Rice",
        "season": "Kharif"
    }

    inputs[field] = value

    with pytest.raises(ValueError):
        predict_supply_risk(
            inputs["state"],
            inputs["district"],
            inputs["crop"],
            inputs["season"],
            2027, 100, 200,
            2.0, 1.8, 1.9,
            180, 0.1, 0.05,
            resources
        )


def test_negative_area_validation(resources):

    with pytest.raises(ValueError):
        predict(resources, area=-100)


def test_negative_production_validation(resources):

    with pytest.raises(ValueError):
        predict(resources, production=-200)


def test_infinite_area_validation(resources):

    with pytest.raises(ValueError):
        predict(resources, area=float("inf"))


def test_nan_production_validation(resources):

    with pytest.raises(ValueError):
        predict(resources, production=float("nan"))


def test_valid_prediction(resources):

    result = predict(resources)

    assert isinstance(result, str)
    assert result in resources[5].classes_
