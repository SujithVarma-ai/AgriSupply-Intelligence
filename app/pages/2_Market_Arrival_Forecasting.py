import streamlit as st
import sys
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.module2.predict_arrivals import (
    load_resources,
    predict_arrivals,
    save_prediction
)

st.set_page_config(
    page_title="Market Arrival Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Market Arrival Forecasting")

st.write(
    "Forecast agricultural commodity arrivals at selected markets "
    "using historical market arrival data and Machine Learning."
)

st.divider()


# --------------------------------------------------
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def get_market_arrival_resources():
    return load_resources()


try:
    model, df = get_market_arrival_resources()

except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()


# --------------------------------------------------
# 3. SESSION STATE MANAGEMENT
# --------------------------------------------------

def restore_selectbox(saved_key, options):
    widget_key = f"{saved_key}_widget"

    if widget_key not in st.session_state:
        saved_value = st.session_state.get(saved_key)

        if saved_value not in options:
            saved_value = options[0] if options else None

        st.session_state[widget_key] = saved_value

    elif st.session_state[widget_key] not in options:
        st.session_state[widget_key] = (
            options[0] if options else None
        )


def save_widget_value(saved_key):
    st.session_state[saved_key] = st.session_state[
        f"{saved_key}_widget"
    ]


# --------------------------------------------------
# 4. INPUT SECTION
# --------------------------------------------------

st.subheader("Select Market Details")

col1, col2 = st.columns(2)

with col1:

    commodities = sorted(
        df["Commodity"].dropna().unique()
    )

    restore_selectbox("arrival_commodity", commodities)

    commodity = st.selectbox(
        "Select Commodity",
        commodities,
        key="arrival_commodity_widget",
        on_change=save_widget_value,
        args=("arrival_commodity",)
    )

    states = sorted(
        df.loc[
            df["Commodity"] == commodity,
            "State"
        ].dropna().unique()
    )

    restore_selectbox("arrival_state", states)

    state = st.selectbox(
        "Select State",
        states,
        key="arrival_state_widget",
        on_change=save_widget_value,
        args=("arrival_state",)
    )

    districts = sorted(
        df.loc[
            (df["Commodity"] == commodity)
            & (df["State"] == state),
            "District"
        ].dropna().unique()
    )

    restore_selectbox("arrival_district", districts)

    district = st.selectbox(
        "Select District",
        districts,
        key="arrival_district_widget",
        on_change=save_widget_value,
        args=("arrival_district",)
    )


with col2:

    markets = sorted(
        df.loc[
            (df["Commodity"] == commodity)
            & (df["State"] == state)
            & (df["District"] == district),
            "Market"
        ].dropna().unique()
    )

    restore_selectbox("arrival_market", markets)

    market = st.selectbox(
        "Select Market",
        markets,
        key="arrival_market_widget",
        on_change=save_widget_value,
        args=("arrival_market",)
    )

    selected_history = df[
        (df["Commodity"] == commodity)
        & (df["State"] == state)
        & (df["District"] == district)
        & (df["Market"] == market)
    ]

    last_date = selected_history["Reported_Date"].max()

    st.info(
        f"Latest historical observation: "
        f"{last_date.strftime('%d %B %Y')}"
    )

    default_forecast_date = (
        last_date.date() + pd.Timedelta(days=1)
    )

    if "arrival_forecast_date" not in st.session_state:
        st.session_state.arrival_forecast_date = default_forecast_date

    # Keep the date valid if the selected market changes
    if st.session_state.arrival_forecast_date < default_forecast_date:
        st.session_state.arrival_forecast_date = default_forecast_date

    forecast_date = st.date_input(
        "Select Forecast Date",
        min_value=default_forecast_date,
        max_value=pd.Timestamp("2100-12-31").date(),
        format="YYYY-MM-DD",
        key="arrival_forecast_date"
    )


# --------------------------------------------------
# 5. PREDICTION
# --------------------------------------------------

st.divider()

if st.button(
    "Forecast Market Arrivals",
    type="primary"
):

    try:

        result = predict_arrivals(
            commodity,
            state,
            district,
            market,
            forecast_date.strftime("%Y-%m-%d"),
            model,
            df
        )

        # Save result for page navigation
        st.session_state.arrival_result = result

        # Save prediction report
        output_path = save_prediction(result)

        st.session_state.arrival_output_path = str(output_path)

        st.success("Market arrival prediction completed!")

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# 6. DISPLAY PERSISTED PREDICTION
# --------------------------------------------------

if "arrival_result" in st.session_state:

    result = st.session_state.arrival_result

    st.divider()
    st.subheader("Forecast Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Market Arrivals",
            f"{result['Predicted_Arrivals_Tonnes']:,.2f} Tonnes"
        )

    with col2:
        st.metric(
            "Last Historical Observation",
            str(result["Last_Historical_Date"])
        )

    st.divider()

    st.subheader("Selected Market Information")

    result_table = pd.DataFrame([result])

    st.dataframe(
        result_table,
        use_container_width=True,
        hide_index=True
    )

    csv_data = result_table.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Report",
        data=csv_data,
        file_name="market_arrival_prediction.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 7. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AgriSupply Intelligence | Market Arrival Forecasting Module"
)
