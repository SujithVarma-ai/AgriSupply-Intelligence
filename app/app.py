import streamlit as st

# Page configuration
st.set_page_config(
    page_title="AgriSupply Intelligence",
    page_icon="🌾",
    layout="wide"
)

# Application title
st.title("🌾 AgriSupply-Intelligence")

st.subheader("AI-Powered Agricultural Decision Support System")

st.write(
    """
    AgriSupply-Intelligence is a machine learning-based
    agricultural decision support system designed to help
    users forecast agricultural production, predict market
    arrivals, assess supply risks and optimize inventory.
    """
)

st.divider()

# Available modules
st.header("Our Prediction Modules")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🌱 Production Forecasting")
    st.write(
        "Forecast agricultural crop production "
        "using historical production data."
    )

    st.subheader("📈 Market Arrival Forecasting")
    st.write(
        "Predict agricultural commodity arrivals "
        "in different markets."
    )

with col2:
    st.subheader("⚠️ Supply Risk Classification")
    st.write(
        "Classify agricultural supply risk into "
        "Low, Medium and High categories."
    )

    st.subheader("📦 Inventory Optimization")
    st.write(
        "Calculate recommended procurement quantities "
        "based on inventory, demand and budget."
    )

st.divider()

st.info(
    "Select a prediction module from the sidebar "
    "to get started."
)

st.caption("AgriSupply-Intelligence | Machine Learning Project")
