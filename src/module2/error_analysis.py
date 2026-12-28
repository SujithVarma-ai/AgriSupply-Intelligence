from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

INPUT_FILE = Path("reports/module2/test_predictions.csv")
OUTPUT_DIR = Path("reports/module2")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD TEST PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE, parse_dates=["Reported_Date"])

REQUIRED_COLUMNS = [
    "Commodity",
    "State",
    "District",
    "Market",
    "Reported_Date",
    "Actual_Arrivals",
    "Predicted_Arrivals"
]

missing_columns = [
    col for col in REQUIRED_COLUMNS if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# --------------------------------------------------
# 3. CALCULATE RESIDUALS AND ABSOLUTE ERRORS
# --------------------------------------------------

df["Residual"] = (
    df["Actual_Arrivals"] - df["Predicted_Arrivals"]
)

df["Absolute_Error"] = df["Residual"].abs()

df["Squared_Error"] = df["Residual"] ** 2

df["Month"] = df["Reported_Date"].dt.month

# --------------------------------------------------
# 4. OVERALL ERROR ANALYSIS
# --------------------------------------------------

under = df[df["Residual"] > 0]
over = df[df["Residual"] < 0]

summary = pd.DataFrame([{
    "Total_Records": len(df),
    "MAE": df["Absolute_Error"].mean(),
    "MSE": df["Squared_Error"].mean(),
    "RMSE": np.sqrt(df["Squared_Error"].mean()),
    "Mean_Residual": df["Residual"].mean(),
    "Median_Absolute_Error": df["Absolute_Error"].median(),
    "Maximum_Absolute_Error": df["Absolute_Error"].max(),
    "Underprediction_Count": len(under),
    "Overprediction_Count": len(over),
    "Exact_Prediction_Count": (df["Residual"] == 0).sum(),
    "Average_Underprediction_Error": under["Absolute_Error"].mean(),
    "Average_Overprediction_Error": over["Absolute_Error"].mean()
}])

summary.to_csv(
    OUTPUT_DIR / "error_analysis_summary.csv",
    index=False
)

# --------------------------------------------------
# 5. ERROR BY COMMODITY
# --------------------------------------------------

error_by_commodity = (
    df.groupby("Commodity")
    .agg(
        Records=("Residual", "size"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Residual=("Residual", "mean"),
        Max_Absolute_Error=("Absolute_Error", "max")
    )
    .sort_values("MAE", ascending=False)
    .reset_index()
)

error_by_commodity.to_csv(
    OUTPUT_DIR / "error_by_commodity.csv",
    index=False
)

# --------------------------------------------------
# 6. ERROR BY MONTH
# --------------------------------------------------

error_by_month = (
    df.groupby("Month")
    .agg(
        Records=("Residual", "size"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Residual=("Residual", "mean"),
        Max_Absolute_Error=("Absolute_Error", "max")
    )
    .sort_values("Month")
    .reset_index()
)

error_by_month.to_csv(
    OUTPUT_DIR / "error_by_month.csv",
    index=False
)

# --------------------------------------------------
# 7. ERROR BY STATE
# --------------------------------------------------

error_by_state = (
    df.groupby("State")
    .agg(
        Records=("Residual", "size"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Residual=("Residual", "mean"),
        Max_Absolute_Error=("Absolute_Error", "max")
    )
    .sort_values("MAE", ascending=False)
    .reset_index()
)

error_by_state.to_csv(
    OUTPUT_DIR / "error_by_state.csv",
    index=False
)

# --------------------------------------------------
# 8. TOP 20 LARGEST PREDICTION ERRORS
# --------------------------------------------------

top_20_errors = (
    df.nlargest(20, "Absolute_Error")
    [[
        "Commodity",
        "State",
        "District",
        "Market",
        "Reported_Date",
        "Actual_Arrivals",
        "Predicted_Arrivals",
        "Residual",
        "Absolute_Error"
    ]]
)

top_20_errors.to_csv(
    OUTPUT_DIR / "top_20_prediction_errors.csv",
    index=False
)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== OVERALL ERROR ANALYSIS ==========")
print(summary.round(3).to_string(index=False))

print("\n========== ERROR BY COMMODITY ==========")
print(error_by_commodity.round(3).to_string(index=False))

print("\n========== ERROR BY MONTH ==========")
print(error_by_month.round(3).to_string(index=False))

print("\n========== ERROR BY STATE ==========")
print(error_by_state.round(3).to_string(index=False))

print("\n========== TOP 20 PREDICTION ERRORS ==========")
print(top_20_errors.to_string(index=False))

print("\nAll five error analysis reports saved successfully.")