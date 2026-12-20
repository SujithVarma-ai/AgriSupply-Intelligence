# Module 4: Inventory Optimization

print("\n===== INVENTORY OPTIMIZATION SYSTEM =====\n")

# 1. Get input information

commodity = input("Enter Commodity: ")

current_inventory = float(input("Enter Current Inventory (tons): "))
expected_demand = float(input("Enter Expected Demand (tons): "))
incoming_supply = float(input("Enter Incoming Supply (tons): "))
lead_time = int(input("Enter Lead Time (days): "))
safety_stock = float(input("Enter Safety Stock (tons): "))
average_daily_demand = float(input("Enter Average Daily Demand (tons): "))

# 2. Validate inputs

if not commodity.strip():
    raise ValueError("Commodity cannot be empty.")

if (
    current_inventory < 0
    or expected_demand < 0
    or incoming_supply < 0
    or lead_time <= 0
    or safety_stock < 0
    or average_daily_demand < 0
):
    raise ValueError("Please enter valid non-negative values. Lead time must be positive.")

# 3. Calculate physical inventory

physical_inventory = current_inventory

# 4. Calculate inventory position

inventory_position = current_inventory + incoming_supply

# 5. Calculate target inventory

target_inventory = expected_demand + safety_stock

# 6. Calculate net replenishment requirement

recommended_order_quantity = max(
    target_inventory - inventory_position, 0
)

# 7. Calculate reorder point

reorder_point = (
    average_daily_demand * lead_time
) + safety_stock

# 8. Determine inventory status

if inventory_position < expected_demand:
    inventory_status = "Shortage"

elif inventory_position < target_inventory:
    inventory_status = "Below Safety Stock"

else:
    inventory_status = "Balanced"

# 9. Determine reorder recommendation

if inventory_position <= reorder_point:
    reorder_recommendation = "Reorder Threshold Reached"

else:
    reorder_recommendation = "No Immediate Reorder Required"

# 10. Display results

print("\n===== INVENTORY OPTIMIZATION RESULT =====")

print(f"\nCommodity: {commodity}")

print(f"Physical Inventory: {physical_inventory} tons")
print(f"Inventory Position: {inventory_position} tons")
print(f"Expected Demand: {expected_demand} tons")
print(f"Safety Stock: {safety_stock} tons")
print(f"Target Inventory: {target_inventory} tons")

print(f"Recommended Order Quantity: {recommended_order_quantity} tons")

print(f"Reorder Point: {reorder_point} tons")
print(f"Inventory Status: {inventory_status}")
print(f"Reorder Recommendation: {reorder_recommendation}")

print(f"Supplier Lead Time: {lead_time} days")

print("\n========================================")
