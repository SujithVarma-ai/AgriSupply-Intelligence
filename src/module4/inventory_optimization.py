# Module 4: Inventory Optimization

print("\n===== INVENTORY OPTIMIZATION SYSTEM =====\n")

# 1. Get inventory information

commodity = input("Enter Commodity: ")

current_inventory = float(input("Enter Current Inventory (tons): "))
incoming_supply = float(input("Enter Incoming Supply (tons): "))
expected_demand = float(input("Enter Expected Demand (tons): "))
safety_stock = float(input("Enter Safety Stock (tons): "))

# 2. Get procurement information

purchase_cost_per_ton = float(
    input("Enter Purchase Cost Per Ton (Rs): ")
)

procurement_budget = float(
    input("Enter Available Procurement Budget (Rs): ")
)

# 3. Validate inputs

if not commodity.strip():
    raise ValueError("Commodity name cannot be empty.")

if (
    current_inventory < 0
    or incoming_supply < 0
    or expected_demand < 0
    or safety_stock < 0
    or purchase_cost_per_ton <= 0
    or procurement_budget < 0
):
    raise ValueError("Please enter valid input values.")

# 4. Calculate inventory position

inventory_position = current_inventory + incoming_supply

# 5. Calculate target inventory

target_inventory = expected_demand + safety_stock

# 6. Calculate required order quantity

required_order_quantity = max(
    target_inventory - inventory_position, 0
)

# 7. Calculate procurement cost

required_procurement_cost = (
    required_order_quantity * purchase_cost_per_ton
)

# 8. Optimize order quantity based on budget

affordable_quantity = (
    procurement_budget / purchase_cost_per_ton
)

recommended_order_quantity = min(
    required_order_quantity,
    affordable_quantity
)

# 9. Calculate final procurement cost

recommended_procurement_cost = (
    recommended_order_quantity * purchase_cost_per_ton
)

# 10. Calculate remaining inventory after demand

projected_inventory = (
    inventory_position
    + recommended_order_quantity
    - expected_demand
)

# 11. Determine optimization status

if recommended_order_quantity >= required_order_quantity:
    optimization_status = "Target Inventory Achievable"

elif recommended_order_quantity > 0:
    optimization_status = "Partial Procurement - Budget Limited"

else:
    optimization_status = "No Procurement Required"

# 12. Display results

print("\n===== INVENTORY OPTIMIZATION RESULT =====")

print(f"\nCommodity: {commodity.title()}")

print(f"Inventory Position: {inventory_position} tons")
print(f"Expected Demand: {expected_demand} tons")
print(f"Target Inventory: {target_inventory} tons")

print(f"\nRequired Order Quantity: {required_order_quantity} tons")
print(f"Affordable Quantity: {affordable_quantity:.2f} tons")

print(
    f"Recommended Order Quantity: "
    f"{recommended_order_quantity:.2f} tons"
)

print(f"\nRequired Procurement Cost: Rs. {required_procurement_cost:.2f}")
print(f"Recommended Procurement Cost: Rs. {recommended_procurement_cost:.2f}")

print(f"Projected Inventory After Demand: {projected_inventory:.2f} tons")

print(f"\nOptimization Status: {optimization_status}")

print("\n==========================================")
