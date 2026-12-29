import sys
from pathlib import Path

import streamlit as st
import pandas as pd


# Project root
ROOT = Path(__file__).resolve().parents[2]

# Add project root to Python path
sys.path.insert(0, str(ROOT))

# Import backend function
from src.module4.inventory_optimization import optimize_inventory


# Page configuration
st.set_page_config(
    page_title="Inventory Optimization",
    page_icon="📦",
    layout="wide"
)

st.title("📦 Inventory Optimization")
st.write(
    "Optimize procurement decisions using current inventory, "
    "expected demand, safety stock, and available budget."
)

st.divider()


# Restore saved widget values
def restore_widget(saved_key, widget_key, default):
    if saved_key in st.session_state and widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state[saved_key]


# Save widget values when changed
def save_widget_value(saved_key, widget_key):
    st.session_state[saved_key] = st.session_state[widget_key]


# Restore previous inputs
restore_widget("saved_commodity", "commodity_widget", "")
restore_widget("saved_current_inventory", "current_inventory_widget", 100.0)
restore_widget("saved_incoming_supply", "incoming_supply_widget", 0.0)
restore_widget("saved_expected_demand", "expected_demand_widget", 150.0)
restore_widget("saved_purchase_cost", "purchase_cost_widget", 25000.0)
restore_widget("saved_budget", "budget_widget", 2000000.0)
restore_widget("saved_safety_stock", "safety_stock_widget", 30.0)
restore_widget("saved_daily_demand", "daily_demand_widget", 10.0)
restore_widget("saved_lead_time", "lead_time_widget", 5)


# Input sections
col1, col2 = st.columns(2)

with col1:

    st.subheader("Inventory Details")

    commodity = st.selectbox(
        "Commodity",
        options=[
            "Rice",
            "Wheat",
            "Maize",
            "Cotton",
            "Sugarcane",
            "Groundnut",
            "Soybean",
            "Pulses"
        ],
        key="commodity_widget",
        on_change=save_widget_value,
        args=("saved_commodity", "commodity_widget")
    )

    current_inventory = st.number_input(
        "Current Inventory (Tonnes)",
        min_value=0.0,
        key="current_inventory_widget",
        on_change=save_widget_value,
        args=("saved_current_inventory", "current_inventory_widget")
    )

    incoming_supply = st.number_input(
        "Incoming Supply (Tonnes)",
        min_value=0.0,
        key="incoming_supply_widget",
        on_change=save_widget_value,
        args=("saved_incoming_supply", "incoming_supply_widget")
    )

    expected_demand = st.number_input(
        "Expected Demand (Tonnes)",
        min_value=0.0,
        key="expected_demand_widget",
        on_change=save_widget_value,
        args=("saved_expected_demand", "expected_demand_widget")
    )


with col2:

    st.subheader("Procurement & Planning")

    purchase_cost = st.number_input(
        "Purchase Cost per Tonne (₹)",
        min_value=0.01,
        key="purchase_cost_widget",
        on_change=save_widget_value,
        args=("saved_purchase_cost", "purchase_cost_widget")
    )

    procurement_budget = st.number_input(
        "Procurement Budget (₹)",
        min_value=0.0,
        key="budget_widget",
        on_change=save_widget_value,
        args=("saved_budget", "budget_widget")
    )

    safety_stock = st.number_input(
        "Safety Stock (Tonnes)",
        min_value=0.0,
        key="safety_stock_widget",
        on_change=save_widget_value,
        args=("saved_safety_stock", "safety_stock_widget")
    )

    average_daily_demand = st.number_input(
        "Average Daily Demand (Tonnes)",
        min_value=0.0,
        key="daily_demand_widget",
        on_change=save_widget_value,
        args=("saved_daily_demand", "daily_demand_widget")
    )

    lead_time = st.number_input(
        "Procurement Lead Time (Days)",
        min_value=1,
        key="lead_time_widget",
        on_change=save_widget_value,
        args=("saved_lead_time", "lead_time_widget")
    )


st.divider()

# Inventory optimization
if st.button(
    "Optimize Inventory",
    type="primary",
    use_container_width=True
):

    try:
        result = optimize_inventory(
            commodity=commodity,
            current_inventory=current_inventory,
            incoming_supply=incoming_supply,
            expected_demand=expected_demand,
            purchase_cost_per_ton=purchase_cost,
            procurement_budget=procurement_budget,
            safety_stock=safety_stock,
            average_daily_demand=average_daily_demand,
            lead_time=lead_time
        )

        # Persist optimization results
        st.session_state.inventory_result = result

        st.success("Inventory optimization completed successfully!")

    except ValueError as e:
        st.error(str(e))


# Retrieve previously calculated result
result = st.session_state.get("inventory_result")


if result:

    st.divider()
    st.header("Inventory Optimization Results")

    st.write(
        f"Optimization results for **{result['commodity']}**"
    )
        # Key performance metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Recommended Order",
        f"{result['recommended_order_quantity']:.2f} Tonnes"
    )

    col2.metric(
        "Projected Inventory",
        f"{result['projected_inventory']:.2f} Tonnes"
    )

    col3.metric(
        "Procurement Cost",
        f"₹{result['recommended_procurement_cost']:,.2f}"
    )

    col4.metric(
        "Remaining Budget",
        f"₹{result['remaining_budget']:,.2f}"
    )

    st.divider()

    # Status indicators
    st.subheader("Inventory Status")

    status_col1, status_col2, status_col3 = st.columns(3)

    status_col1.info(
        f"**Inventory:** {result['inventory_status']}"
    )

    status_col2.info(
        f"**Optimization:** {result['optimization_status']}"
    )

    status_col3.info(
        f"**Reorder:** {result['reorder_recommendation']}"
    )

    st.divider()

    # Detailed calculation results
    st.subheader("Detailed Optimization Report")

    report = {
        "Parameter": [
            "Current Inventory",
            "Incoming Supply",
            "Inventory Position",
            "Expected Demand",
            "Safety Stock",
            "Target Inventory",
            "Required Order Quantity",
            "Affordable Quantity",
            "Recommended Order Quantity",
            "Required Procurement Cost",
            "Recommended Procurement Cost",
            "Remaining Budget",
            "Projected Inventory",
            "Reorder Point"
        ],

        "Value": [
            result["current_inventory"],
            result["incoming_supply"],
            result["inventory_position"],
            result["expected_demand"],
            result["safety_stock"],
            result["target_inventory"],
            result["required_order_quantity"],
            result["affordable_quantity"],
            result["recommended_order_quantity"],
            result["required_procurement_cost"],
            result["recommended_procurement_cost"],
            result["remaining_budget"],
            result["projected_inventory"],
            result["reorder_point"]
        ]
    }

    report_df = pd.DataFrame(report)

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    # CSV download
    csv_data = report_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Inventory Optimization Report",
        data=csv_data,
        file_name="inventory_optimization_report.csv",
        mime="text/csv",
        use_container_width=True
    )
