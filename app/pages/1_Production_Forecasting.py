import streamlit as st
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.module1.predict_production import (
    load_resources,
    predict_production
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Production Forecasting",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Crop Production Forecasting")
st.write(
    "Predict future crop production using historical "
    "agricultural data and a trained Machine Learning model."
)

st.divider()


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def get_resources():
    return load_resources()


try:
    model, historical_df = get_resources()
except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Enter Prediction Details")

col1, col2 = st.columns(2)

with col1:
    states = sorted(historical_df["state"].dropna().unique())

    state = st.selectbox(
        "Select State",
        states
    )

    districts = sorted(
        historical_df.loc[
            historical_df["state"] == state, "district"
        ].dropna().unique()
    )

    district = st.selectbox(
        "Select District",
        districts
    )

    crops = sorted(
        historical_df.loc[
            (historical_df["state"] == state)
            & (historical_df["district"] == district),
            "crop"
        ].dropna().unique()
    )

    crop = st.selectbox(
        "Select Crop",
        crops
    )

with col2:
    seasons = sorted(
        historical_df.loc[
            (historical_df["state"] == state)
            & (historical_df["district"] == district)
            & (historical_df["crop"] == crop),
            "season"
        ].dropna().unique()
    )

    season = st.selectbox(
        "Select Season",
        seasons
    )

    future_year = st.number_input(
        "Prediction Year",
        min_value=2016,
        max_value=2100,
        value=2026,
        step=1
    )

    area = st.number_input(
        "Cultivated Area (hectares)",
        min_value=0.01,
        value=1000.0,
        step=100.0
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Predict Production", type="primary"):

    try:
        prediction = predict_production(
            state,
            district,
            crop,
            season,
            int(future_year),
            float(area),
            model,
            historical_df
        )

        st.divider()

        st.subheader("Prediction Result")

        st.success("Production prediction completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Production", f"{prediction:,.2f} tonnes")

        with col2:
            st.metric("Cultivated Area", f"{area:,.2f} hectares")

        st.write(f"**State:** {state}")
        st.write(f"**District:** {district}")
        st.write(f"**Crop:** {crop}")
        st.write(f"**Season:** {season}")
        st.write(f"**Prediction Year:** {int(future_year)}")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
