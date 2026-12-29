def optimize_inventory(
    commodity,
    current_inventory,
    incoming_supply,
    expected_demand,
    purchase_cost_per_ton,
    procurement_budget,
    safety_stock,
    average_daily_demand,
    lead_time
):
    # 1. Validate inputs

    if not commodity or not commodity.strip():
        raise ValueError("Commodity name cannot be empty.")

    if (
        current_inventory < 0
        or incoming_supply < 0
        or expected_demand < 0
        or purchase_cost_per_ton <= 0
        or procurement_budget < 0
        or safety_stock < 0
        or average_daily_demand < 0
        or lead_time <= 0
    ):
        raise ValueError(
            "Invalid inputs. Values must be non-negative, "
            "purchase cost must be positive, and lead time "
            "must be greater than zero."
        )

    # 2. Calculate inventory position

    inventory_position = current_inventory + incoming_supply

    # 3. Calculate target inventory

    target_inventory = expected_demand + safety_stock

    # 4. Calculate required order quantity

    required_order_quantity = max(
        target_inventory - inventory_position, 0
    )

    # 5. Calculate affordable quantity

    affordable_quantity = (
        procurement_budget / purchase_cost_per_ton
    )

    # 6. Calculate recommended order quantity

    recommended_order_quantity = min(
        required_order_quantity,
        affordable_quantity
    )

    # 7. Calculate procurement costs

    required_procurement_cost = (
        required_order_quantity * purchase_cost_per_ton
    )

    recommended_procurement_cost = (
        recommended_order_quantity * purchase_cost_per_ton
    )

    remaining_budget = (
        procurement_budget - recommended_procurement_cost
    )

    # 8. Calculate projected inventory

    projected_inventory = (
        inventory_position
        + recommended_order_quantity
        - expected_demand
    )

    # 9. Calculate reorder point

    reorder_point = (
        average_daily_demand * lead_time
    ) + safety_stock

    # 10. Determine inventory status

    if inventory_position < expected_demand:
        inventory_status = "Demand Shortage"

    elif inventory_position < target_inventory:
        inventory_status = "Below Target Inventory"

    else:
        inventory_status = "Target Inventory Available"

    # 11. Determine optimization status

    if required_order_quantity == 0:
        optimization_status = "No Procurement Required"

    elif recommended_order_quantity >= required_order_quantity:
        optimization_status = "Target Inventory Achievable"

    elif recommended_order_quantity > 0:
        optimization_status = "Partial Procurement - Budget Limited"

    else:
        optimization_status = "Procurement Not Affordable"

    # 12. Determine reorder recommendation

    if inventory_position <= reorder_point:
        reorder_recommendation = "Reorder Threshold Reached"

    else:
        reorder_recommendation = "No Immediate Reorder Required"

    # 13. Return results

    return {
        "commodity": commodity.strip().title(),
        "current_inventory": current_inventory,
        "incoming_supply": incoming_supply,
        "inventory_position": inventory_position,
        "expected_demand": expected_demand,
        "safety_stock": safety_stock,
        "target_inventory": target_inventory,
        "purchase_cost_per_ton": purchase_cost_per_ton,
        "procurement_budget": procurement_budget,
        "required_order_quantity": required_order_quantity,
        "affordable_quantity": affordable_quantity,
        "recommended_order_quantity": recommended_order_quantity,
        "required_procurement_cost": required_procurement_cost,
        "recommended_procurement_cost": recommended_procurement_cost,
        "remaining_budget": remaining_budget,
        "projected_inventory": projected_inventory,
        "average_daily_demand": average_daily_demand,
        "lead_time": lead_time,
        "reorder_point": reorder_point,
        "inventory_status": inventory_status,
        "optimization_status": optimization_status,
        "reorder_recommendation": reorder_recommendation
    }
