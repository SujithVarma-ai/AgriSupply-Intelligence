
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "module1"
    / "test_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "module1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load test predictions
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "crop_year",
    "crop",
    "actual_production",
    "predicted_production",
    "residual",
    "absolute_error",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

if df.empty:
    raise ValueError("Test predictions file is empty.")

df = df.dropna(subset=required_columns).copy()


# --------------------------------------------------
# 3. Overall error analysis
# --------------------------------------------------

overall_summary = pd.DataFrame([{
    "total_records": len(df),
    "MAE": df["absolute_error"].mean(),
    "MSE": np.mean(df["residual"] ** 2),
    "RMSE": np.sqrt(np.mean(df["residual"] ** 2)),
    "mean_residual": df["residual"].mean(),
    "median_absolute_error": df["absolute_error"].median(),
    "maximum_absolute_error": df["absolute_error"].max(),
}])

print("\nOVERALL ERROR ANALYSIS")
print(overall_summary.to_string(index=False))

overall_summary.to_csv(
    OUTPUT_DIR / "error_analysis_summary.csv",
    index=False
)


# --------------------------------------------------
# 4. Error analysis by crop
# --------------------------------------------------

crop_analysis = (
    df.groupby("crop")
    .agg(
        records=("absolute_error", "count"),
        MAE=("absolute_error", "mean"),
        RMSE=("residual", lambda x: np.sqrt(np.mean(x ** 2))),
        mean_residual=("residual", "mean"),
        max_absolute_error=("absolute_error", "max"),
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

print("\nERROR ANALYSIS BY CROP")
print(crop_analysis.head(10).to_string(index=False))

crop_analysis.to_csv(
    OUTPUT_DIR / "error_by_crop.csv",
    index=False
)


# --------------------------------------------------
# 5. Error analysis by year
# --------------------------------------------------

year_analysis = (
    df.groupby("crop_year")
    .agg(
        records=("absolute_error", "count"),
        MAE=("absolute_error", "mean"),
        RMSE=("residual", lambda x: np.sqrt(np.mean(x ** 2))),
        mean_residual=("residual", "mean"),
        max_absolute_error=("absolute_error", "max"),
    )
    .reset_index()
    .sort_values("crop_year")
)

print("\nERROR ANALYSIS BY YEAR")
print(year_analysis.to_string(index=False))

year_analysis.to_csv(
    OUTPUT_DIR / "error_by_year.csv",
    index=False
)


# --------------------------------------------------
# 6. Identify largest prediction errors
# --------------------------------------------------

largest_errors = (
    df.nlargest(20, "absolute_error")
)

print("\nTOP 20 LARGEST PREDICTION ERRORS")

print(
    largest_errors[
        [
            "crop_year",
            "crop",
            "actual_production",
            "predicted_production",
            "residual",
            "absolute_error",
        ]
    ].to_string(index=False)
)

largest_errors.to_csv(
    OUTPUT_DIR / "largest_prediction_errors.csv",
    index=False
)


print("\nError analysis completed successfully.")
print(f"Reports saved in: {OUTPUT_DIR}")
