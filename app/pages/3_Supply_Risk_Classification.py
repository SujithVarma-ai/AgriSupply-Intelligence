import streamlit as st
import pandas as pd
import sys
from pathlib import Path
import pandas as pd

# Project path
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.module3.single_risk_predict import (
    load_resources,
    predict_supply_risk
)


# Page configuration
st.set_page_config(
    page_title="Supply Risk Classification",
    page_icon="🌾",
    layout="wide"
)


# Load resources
@st.cache_resource
def get_supply_risk_resources():
    return load_resources()

@st.cache_data
def get_supply_risk_data():

    data_path = ROOT / "data" / "processed" / "supply_risk_features.csv"

    df = pd.read_csv(data_path)

    return df


resources = get_supply_risk_resources()
df = get_supply_risk_data()


# Page heading
st.title("🌾 Agricultural Supply Risk Classification")

st.write(
    "Predict agricultural supply risk using historical "
    "production, yield and growth indicators."
)

st.divider()


# Input section
st.subheader("Enter Agricultural Details")

col1, col2 = st.columns(2)


with col1:

    st.markdown("### Location & Crop Details")

    # State dropdown
    state_options = sorted(
        df["state"].dropna().unique()
    )

    state = st.selectbox(
        "State",
        state_options,
        key="risk_state"
    )

    # District dropdown based on selected state
    district_options = sorted(
        df.loc[df["state"] == state, "district"]
        .dropna()
        .unique()
    )

    district = st.selectbox(
        "District",
        district_options,
        key="risk_district"
    )

    # Crop dropdown based on selected district
    crop_options = sorted(
        df.loc[
            (df["state"] == state) &
            (df["district"] == district),
            "crop"
        ]
        .dropna()
        .unique()
    )

    crop = st.selectbox(
        "Crop",
        crop_options,
        key="risk_crop"
    )

    # Season dropdown based on selected crop
    season_options = sorted(
        df.loc[
            (df["state"] == state) &
            (df["district"] == district) &
            (df["crop"] == crop),
            "season"
        ]
        .dropna()
        .unique()
    )

    season = st.selectbox(
        "Season",
        season_options,
        key="risk_season"
    )

    crop_year = st.number_input(
        "Crop Year",
        min_value=1900,
        max_value=2100,
        value=2025,
        step=1,
        key="risk_crop_year"
    )

    area = st.number_input(
        "Cultivated Area",
        min_value=0.0,
        value=100.0,
        step=1.0,
        key="risk_area"
    )

with col2:

    st.markdown("### Production & Yield Indicators")

    production = st.number_input(
        "Production",
        min_value=0.0,
        value=500.0,
        step=1.0,
        key="risk_production"
    )

    yield_value = st.number_input(
        "Current Yield",
        min_value=0.0,
        value=5.0,
        step=0.1,
        key="risk_yield"
    )

    previous_yield = st.number_input(
        "Previous Year Yield",
        min_value=0.0,
        value=4.8,
        step=0.1,
        key="risk_previous_yield"
    )

    production_rolling_mean_prev_3 = st.number_input(
        "Previous 3 Observations Production Average",
        min_value=0.0,
        value=450.0,
        step=1.0,
        key="risk_rolling_mean"
    )

    previous_production = st.number_input(
        "Previous Year Production",
        min_value=0.0,
        value=470.0,
        step=1.0,
        key="risk_previous_production"
    )

    production_growth = st.number_input(
        "Production Growth",
        value=0.05,
        step=0.01,
        format="%.4f",
        key="risk_production_growth"
    )

    yield_growth = st.number_input(
        "Yield Growth",
        value=0.04,
        step=0.01,
        format="%.4f",
        key="risk_yield_growth"
    )


st.divider()


# Prediction button
if st.button(
    "Predict Supply Risk",
    type="primary",
    use_container_width=True
):

    if not all([
        state.strip(),
        district.strip(),
        crop.strip(),
        season.strip()
    ]):

        st.error("Please enter all location and crop details.")

    else:

        try:

            prediction = predict_supply_risk(
                state=state.strip(),
                district=district.strip(),
                crop=crop.strip(),
                season=season.strip(),
                crop_year=crop_year,
                area=area,
                production=production,
                yield_value=yield_value,
                previous_yield=previous_yield,
                production_rolling_mean_prev_3=production_rolling_mean_prev_3,
                previous_production=previous_production,
                production_growth=production_growth,
                yield_growth=yield_growth,
                resources=resources
            )

            st.session_state.risk_result = {
                "State": state,
                "District": district,
                "Crop": crop,
                "Season": season,
                "Crop Year": crop_year,
                "Area": area,
                "Production": production,
                "Yield": yield_value,
                "Previous Yield": previous_yield,
                "Previous 3 Observations Production Average": production_rolling_mean_prev_3,
                "Previous Production": previous_production,
                "Production Growth": production_growth,
                "Yield Growth": yield_growth,
                "Predicted Supply Risk": prediction
            }

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# Display persistent prediction result
if "risk_result" in st.session_state:

    result = st.session_state.risk_result

    st.divider()

    st.subheader("Supply Risk Prediction Result")

    st.metric(
        "Predicted Supply Risk",
        result["Predicted Supply Risk"]
    )

    st.success("Supply risk classification completed.")

    st.markdown("### Prediction Details")

    result_df = pd.DataFrame(
        [result]
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Supply Risk Report",
        data=csv_data,
        file_name="supply_risk_prediction_report.csv",
        mime="text/csv"
    )

    st.caption(
        "This is a model-estimated classification, not a guarantee "
        "of actual agricultural supply conditions."
    )
