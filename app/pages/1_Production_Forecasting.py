import streamlit as st
import sys
from pathlib import Path
import pandas as pd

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
# SESSION STATE MANAGEMENT
# --------------------------------------------------

def save_widget_value(saved_key):
    """Copy widget value into persistent session state."""
    st.session_state[saved_key] = st.session_state[
        f"{saved_key}_widget"
    ]


def restore_widget(saved_key, options, default=None):
    """Restore a widget value after page navigation."""
    widget_key = f"{saved_key}_widget"

    if widget_key not in st.session_state:
        saved_value = st.session_state.get(saved_key, default)

        if saved_value not in options:
            saved_value = options[0] if options else None

        st.session_state[widget_key] = saved_value

    elif st.session_state[widget_key] not in options:
        st.session_state[widget_key] = (
            options[0] if options else None
        )


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def get_production_resources():
    return load_resources()


try:
    model, historical_df = get_production_resources()
except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Enter Prediction Details")

col1, col2 = st.columns(2)

with col1:

    states = sorted(
        historical_df["state"].dropna().unique()
    )

    restore_widget("production_state", states)

    state = st.selectbox(
        "Select State",
        states,
        key="production_state_widget",
        on_change=save_widget_value,
        args=("production_state",)
    )

    districts = sorted(
        historical_df.loc[
            historical_df["state"] == state,
            "district"
        ].dropna().unique()
    )

    restore_widget("production_district", districts)

    district = st.selectbox(
        "Select District",
        districts,
        key="production_district_widget",
        on_change=save_widget_value,
        args=("production_district",)
    )

    crops = sorted(
        historical_df.loc[
            (historical_df["state"] == state)
            & (historical_df["district"] == district),
            "crop"
        ].dropna().unique()
    )

    restore_widget("production_crop", crops)

    crop = st.selectbox(
        "Select Crop",
        crops,
        key="production_crop_widget",
        on_change=save_widget_value,
        args=("production_crop",)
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

    restore_widget("production_season", seasons)

    season = st.selectbox(
        "Select Season",
        seasons,
        key="production_season_widget",
        on_change=save_widget_value,
        args=("production_season",)
    )

    if "production_year" not in st.session_state:
        st.session_state.production_year = 2026

    future_year = st.number_input(
        "Prediction Year",
        min_value=2016,
        max_value=2100,
        step=1,
        key="production_year"
    )

    if "production_area" not in st.session_state:
        st.session_state.production_area = 1000.0

    area = st.number_input(
        "Cultivated Area (hectares)",
        min_value=0.01,
        step=100.0,
        key="production_area"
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

        # Save prediction independently of the page widgets
        st.session_state.production_result = {
            "prediction": prediction,
            "state": state,
            "district": district,
            "crop": crop,
            "season": season,
            "year": int(future_year),
            "area": float(area)
        }

        st.success("Production prediction completed!")

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# DISPLAY PERSISTED PREDICTION
# --------------------------------------------------

if "production_result" in st.session_state:

    result = st.session_state.production_result

    st.divider()
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Production",
            f"{result['prediction']:,.2f} tonnes"
        )

    with col2:
        st.metric(
            "Cultivated Area",
            f"{result['area']:,.2f} hectares"
        )

    st.write(f"**State:** {result['state']}")
    st.write(f"**District:** {result['district']}")
    st.write(f"**Crop:** {result['crop']}")
    st.write(f"**Season:** {result['season']}")
    st.write(f"**Prediction Year:** {result['year']}")
    
    # Create production prediction report
    report_data = {
        "State": [result["state"]],
        "District": [result["district"]],
        "Crop": [result["crop"]],
        "Season": [result["season"]],
        "Prediction_Year": [result["year"]],
        "Cultivated_Area_Hectares": [result["area"]],
        "Predicted_Production_Tonnes": [result["prediction"]]
    }

    report_df = pd.DataFrame(report_data)

    csv_data = report_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Production Prediction Report",
        data=csv_data,
        file_name="production_prediction_report.csv",
        mime="text/csv"
    )