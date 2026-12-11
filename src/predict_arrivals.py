from pathlib import Path
import joblib
import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

MODEL_FILE = Path("models/module2/best_market_arrival_model.pkl")
INPUT_FILE = Path("data/processed/market_arrivals_series.csv")

OUTPUT_DIR = Path("reports/module2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "predicted_market_arrivals.csv"


# --------------------------------------------------
# 2. LOAD MODEL AND DATA
# --------------------------------------------------

model = joblib.load(MODEL_FILE)

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Reported_Date"]
)

SERIES_KEYS = [
    "Commodity",
    "State",
    "District",
    "Market"
]


# --------------------------------------------------
# 3. GET USER INPUT
# --------------------------------------------------

print("\n===================================")
print("AGRICULTURAL MARKET ARRIVAL PREDICTION")
print("===================================")

commodity = input("Enter Commodity: ").strip()
state = input("Enter State: ").strip()
district = input("Enter District: ").strip()
market = input("Enter Market: ").strip()
forecast_date_input = input(
    "Enter Forecast Date (YYYY-MM-DD): "
).strip()


# --------------------------------------------------
# 4. VALIDATE INPUT
# --------------------------------------------------

user_values = [commodity, state, district, market]

if not all(user_values):
    raise ValueError("All market details are required.")

try:
    forecast_date = pd.to_datetime(
        forecast_date_input,
        format="%Y-%m-%d",
        errors="raise"
    )
except ValueError:
    raise ValueError(
        "Invalid date. Please enter the date in YYYY-MM-DD format."
    )


# --------------------------------------------------
# 5. FIND SELECTED MARKET SERIES
# --------------------------------------------------

selected_df = df.copy()

for column, value in zip(SERIES_KEYS, user_values):

    selected_df = selected_df[
        selected_df[column].astype(str).str.strip().str.casefold()
        == value.casefold()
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


# --------------------------------------------------
# 6. PREPARE HISTORICAL FEATURES
# --------------------------------------------------

last_date = selected_df["Reported_Date"].iloc[-1]

if forecast_date <= last_date:
    raise ValueError(
        f"Forecast date must be after the last historical date "
        f"({last_date.date()})."
    )

previous_arrivals = (
    selected_df["Arrivals_Tonnes"].tail(3).to_numpy()
)


# --------------------------------------------------
# 7. CREATE PREDICTION INPUT
# --------------------------------------------------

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


# --------------------------------------------------
# 8. GENERATE PREDICTION
# --------------------------------------------------

predicted_arrivals = model.predict(input_df)[0]

predicted_arrivals = max(0, predicted_arrivals)


# --------------------------------------------------
# 9. DISPLAY AND SAVE PREDICTION
# --------------------------------------------------

result = pd.DataFrame([{
    "Commodity": input_row["Commodity"],
    "State": input_row["State"],
    "District": input_row["District"],
    "Market": input_row["Market"],
    "Forecast_Date": forecast_date.date(),
    "Last_Historical_Date": last_date.date(),
    "Predicted_Arrivals_Tonnes": predicted_arrivals
}])

result.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\n===================================")
print("MARKET ARRIVAL PREDICTION COMPLETED")
print("===================================")

print("\nSelected Market:")
print("Commodity:", input_row["Commodity"])
print("State:", input_row["State"])
print("District:", input_row["District"])
print("Market:", input_row["Market"])

print("\nForecast Date:", forecast_date.date())

print(
    "\nPredicted Market Arrivals:",
    round(predicted_arrivals, 2),
    "Tonnes"
)

print("\nLast Historical Observation:", last_date.date())

print("\nSaved to:", OUTPUT_FILE)
