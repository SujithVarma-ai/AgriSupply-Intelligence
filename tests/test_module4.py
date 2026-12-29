
import pytest

from src.module4.inventory_optimization import optimize_inventory


def test_valid_inventory_optimization():

    result = optimize_inventory(
        "Rice", 100, 50, 200,
        25000, 2000000, 30, 10, 5
    )

    assert result["recommended_order_quantity"] == 80
    assert result["projected_inventory"] == 30
    assert result["recommended_procurement_cost"] == 2000000


@pytest.mark.parametrize(
    "commodity,current_inventory,incoming_supply,expected_demand,"
    "purchase_cost,budget,safety_stock,daily_demand,lead_time",
    [
        ("", 100, 50, 200, 25000, 2000000, 30, 10, 5),
        ("Rice", -10, 50, 200, 25000, 2000000, 30, 10, 5),
        ("Rice", 100, -50, 200, 25000, 2000000, 30, 10, 5),
        ("Rice", 100, 50, -200, 25000, 2000000, 30, 10, 5),
        ("Rice", 100, 50, 200, 0, 2000000, 30, 10, 5),
        ("Rice", 100, 50, 200, 25000, -1000, 30, 10, 5),
        ("Rice", 100, 50, 200, 25000, 2000000, 30, 10, 0)
    ]
)
def test_invalid_inventory_inputs(
    commodity,
    current_inventory,
    incoming_supply,
    expected_demand,
    purchase_cost,
    budget,
    safety_stock,
    daily_demand,
    lead_time
):

    with pytest.raises(ValueError):
        optimize_inventory(
            commodity,
            current_inventory,
            incoming_supply,
            expected_demand,
            purchase_cost,
            budget,
            safety_stock,
            daily_demand,
            lead_time
        )


def test_budget_constraint():

    result = optimize_inventory(
        "Rice", 100, 0, 200,
        25000, 500000, 30, 10, 5
    )

    assert result["recommended_procurement_cost"] <= 500000
    assert (
        result["recommended_order_quantity"]
        <= result["required_order_quantity"]
    )


def test_no_procurement_required():

    result = optimize_inventory(
        "Rice", 300, 50, 200,
        25000, 2000000, 30, 10, 5
    )

    assert result["required_order_quantity"] == 0
    assert result["recommended_order_quantity"] == 0
    assert result["optimization_status"] == "No Procurement Required"
