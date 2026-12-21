# Module 4: Inventory Optimization

print("\n===== INVENTORY OPTIMIZATION SYSTEM =====\n")

# 1. Get inventory information

commodity = input("Enter Commodity: ").strip()

current_inventory = float(
    input("Enter Current Inventory (tons): ")
)

incoming_supply = float(
    input("Enter Incoming Supply (tons): ")
)

expected_demand = float(
    input("Enter Expected Demand (tons): ")
)

# 2. Get procurement information

purchase_cost_per_ton = float(
    input("Enter Purchase Cost Per Ton (Rs): ")
)

procurement_budget = float(
    input("Enter Available Procurement Budget (Rs): ")
)

# 3. Get additional inventory planning information

safety_stock = float(
    input("Enter Safety Stock (tons): ")
)

average_daily_demand = float(
    input("Enter Average Daily Demand (tons/day): ")
)

lead_time = int(
    input("Enter Supplier Lead Time (days): ")
)

# 4. Validate inputs

if not commodity:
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

# 5. Calculate inventory position

inventory_position = (
    current_inventory + incoming_supply
)

# 6. Calculate target inventory

target_inventory = (
    expected_demand + safety_stock
)

# 7. Calculate required order quantity

required_order_quantity = max(
    target_inventory - inventory_position,
    0
)

# 8. Calculate affordable quantity

affordable_quantity = (
    procurement_budget / purchase_cost_per_ton
)

# 9. Calculate recommended order quantity

recommended_order_quantity = min(
    required_order_quantity,
    affordable_quantity
)

# 10. Calculate procurement costs

required_procurement_cost = (
    required_order_quantity * purchase_cost_per_ton
)

recommended_procurement_cost = (
    recommended_order_quantity * purchase_cost_per_ton
)

remaining_budget = (
    procurement_budget - recommended_procurement_cost
)

# 11. Calculate projected inventory after demand

projected_inventory = (
    inventory_position
    + recommended_order_quantity
    - expected_demand
)

# 12. Calculate reorder point

reorder_point = (
    average_daily_demand * lead_time
) + safety_stock

# 13. Determine inventory status

if inventory_position < expected_demand:
    inventory_status = "Demand Shortage"

elif inventory_position < target_inventory:
    inventory_status = "Below Target Inventory"

else:
    inventory_status = "Target Inventory Available"

# 14. Determine optimization status

if required_order_quantity == 0:
    optimization_status = "No Procurement Required"

elif recommended_order_quantity >= required_order_quantity:
    optimization_status = "Target Inventory Achievable"

elif recommended_order_quantity > 0:
    optimization_status = "Partial Procurement - Budget Limited"

else:
    optimization_status = "Procurement Not Affordable"

# 15. Determine reorder recommendation

if inventory_position <= reorder_point:
    reorder_recommendation = "Reorder Threshold Reached"

else:
    reorder_recommendation = "No Immediate Reorder Required"

# 16. Display results

print("\n===== INVENTORY OPTIMIZATION RESULT =====")

print(f"\nCommodity: {commodity.title()}")

print("\n--- Inventory Information ---")

print(f"Current Inventory: {current_inventory:.2f} tons")
print(f"Incoming Supply: {incoming_supply:.2f} tons")
print(f"Inventory Position: {inventory_position:.2f} tons")
print(f"Expected Demand: {expected_demand:.2f} tons")
print(f"Safety Stock: {safety_stock:.2f} tons")
print(f"Target Inventory: {target_inventory:.2f} tons")

print("\n--- Procurement Information ---")

print(f"Purchase Cost Per Ton: Rs. {purchase_cost_per_ton:.2f}")
print(f"Available Budget: Rs. {procurement_budget:.2f}")

print(f"Required Order Quantity: {required_order_quantity:.2f} tons")
print(f"Affordable Quantity: {affordable_quantity:.2f} tons")
print(f"Recommended Order Quantity: {recommended_order_quantity:.2f} tons")

print(f"Required Procurement Cost: Rs. {required_procurement_cost:.2f}")
print(f"Recommended Procurement Cost: Rs. {recommended_procurement_cost:.2f}")
print(f"Remaining Budget: Rs. {remaining_budget:.2f}")

print("\n--- Inventory Planning ---")

print(f"Average Daily Demand: {average_daily_demand:.2f} tons/day")
print(f"Supplier Lead Time: {lead_time} days")
print(f"Reorder Point: {reorder_point:.2f} tons")

print(f"Projected Inventory After Demand: {projected_inventory:.2f} tons")

print("\n--- Final Recommendations ---")

print(f"Inventory Status: {inventory_status}")
print(f"Optimization Status: {optimization_status}")
print(f"Reorder Recommendation: {reorder_recommendation}")

print("\n==========================================")
