from src.module4.inventory_optimization import optimize_inventory


def test_inventory_optimization_workflow():

    # Step 1: Provide valid inventory inputs
    result = optimize_inventory(
        commodity="rice",
        current_inventory=100,
        incoming_supply=20,
        expected_demand=150,
        purchase_cost_per_ton=10,
        procurement_budget=500,
        safety_stock=30,
        average_daily_demand=5,
        lead_time=4
    )

    # Step 2: Verify calculated inventory position
    assert result["inventory_position"] == 120

    # Step 3: Verify target inventory
    assert result["target_inventory"] == 180

    # Step 4: Verify required and affordable quantities
    assert result["required_order_quantity"] == 60
    assert result["affordable_quantity"] == 50
    assert result["recommended_order_quantity"] == 50

    # Step 5: Verify procurement cost and remaining budget
    assert result["recommended_procurement_cost"] == 500
    assert result["remaining_budget"] == 0

    # Step 6: Verify projected inventory
    assert result["projected_inventory"] == 20

    # Step 7: Verify status outputs
    assert result["inventory_status"] == "Demand Shortage"

    assert (
        result["optimization_status"]
        == "Partial Procurement - Budget Limited"
    )
