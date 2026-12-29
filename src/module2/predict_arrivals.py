from pathlib import Path
import joblib
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "module2"
    / "best_market_arrival_model.pkl"
)

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "market_arrivals_series.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "module2"
OUTPUT_FILE = OUTPUT_DIR / "predicted_market_arrivals.csv"

SERIES_KEYS = [
    "Commodity",
    "State",
    "District",
    "Market"
]


# --------------------------------------------------
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

def load_resources():

    model = joblib.load(MODEL_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["Reported_Date"]
    )

    return model, df


# --------------------------------------------------
# 3. MARKET ARRIVAL PREDICTION FUNCTION
# --------------------------------------------------

def predict_arrivals(
    commodity,
    state,
    district,
    market,
    forecast_date,
    model,
    df
):

    # Validate inputs
    user_values = [
        commodity,
        state,
        district,
        market
    ]

    if not all(str(value).strip() for value in user_values):
        raise ValueError("All market details are required.")

    try:
        forecast_date = pd.to_datetime(
            forecast_date,
            format="%Y-%m-%d",
            errors="raise"
        )
    except (ValueError, TypeError):
        raise ValueError(
            "Invalid forecast date. Use YYYY-MM-DD format."
        )

    # Find selected market series
    selected_df = df.copy()

    for column, value in zip(SERIES_KEYS, user_values):

        selected_df = selected_df[
            selected_df[column].astype(str).str.strip().str.casefold()
            == str(value).strip().casefold()
        ]

    if selected_df.empty:
        raise ValueError(
            "Market details not found in historical dataset. "
            "Check the commodity, state, district and market names."
        )

    selected_df = selected_df.sort_values("Reported_Date")

    if len(selected_df) < 3:
        raise ValueError(
            "Insufficient historical observations. "
            "At least 3 observations are required."
        )

    # Historical validation
    last_date = selected_df["Reported_Date"].iloc[-1]

    if forecast_date <= last_date:
        raise ValueError(
            f"Forecast date must be after the last historical date "
            f"({last_date.date()})."
        )

    # Prepare historical features
    previous_arrivals = (
        selected_df["Arrivals_Tonnes"].tail(3).to_numpy()
    )

    # Create model input
    input_row = {
        "Commodity": selected_df["Commodity"].iloc[-1],
        "State": selected_df["State"].iloc[-1],
        "District": selected_df["District"].iloc[-1],
        "Market": selected_df["Market"].iloc[-1],

        "Year": forecast_date.year,
        "Month": forecast_date.month,
        "Day": forecast_date.day,
        "DayOfWeek": forecast_date.day_of_week,
        "DayOfYear": forecast_date.day_of_year,

        "Lag_1": previous_arrivals[-1],
        "Lag_2": previous_arrivals[-2],
        "Lag_3": previous_arrivals[-3],

        "Rolling_Mean_3": previous_arrivals.mean()
    }

    input_df = pd.DataFrame([input_row])

    # Generate prediction
    predicted_arrivals = model.predict(input_df)[0]

    predicted_arrivals = max(0, predicted_arrivals)

    # Return results
    result = {
        "Commodity": input_row["Commodity"],
        "State": input_row["State"],
        "District": input_row["District"],
        "Market": input_row["Market"],
        "Forecast_Date": forecast_date.date(),
        "Last_Historical_Date": last_date.date(),
        "Predicted_Arrivals_Tonnes": float(predicted_arrivals)
    }

    return result


# --------------------------------------------------
# 4. SAVE PREDICTION
# --------------------------------------------------

def save_prediction(result):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result_df = pd.DataFrame([result])

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    return OUTPUT_FILE


# --------------------------------------------------
# 5. COMMAND-LINE INTERFACE
# --------------------------------------------------

def main():

    print("Loading market arrival prediction model...")

    model, df = load_resources()

    print("Model and historical data loaded.")

    print("\n===================================")
    print("AGRICULTURAL MARKET ARRIVAL PREDICTION")
    print("===================================")

    commodity = input("Enter Commodity: ").strip()
    state = input("Enter State: ").strip()
    district = input("Enter District: ").strip()
    market = input("Enter Market: ").strip()

    forecast_date = input(
        "Enter Forecast Date (YYYY-MM-DD): "
    ).strip()

    result = predict_arrivals(
        commodity,
        state,
        district,
        market,
        forecast_date,
        model,
        df
    )

    output_path = save_prediction(result)

    print("\n===================================")
    print("MARKET ARRIVAL PREDICTION COMPLETED")
    print("===================================")

    print("\nSelected Market:")

    print("Commodity:", result["Commodity"])
    print("State:", result["State"])
    print("District:", result["District"])
    print("Market:", result["Market"])

    print("\nForecast Date:", result["Forecast_Date"])

    print(
        "\nPredicted Market Arrivals:",
        round(result["Predicted_Arrivals_Tonnes"], 2),
        "Tonnes"
    )

    print("\nLast Historical Observation:", result["Last_Historical_Date"])

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
