import pandas as pd
import numpy as np
import os


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_PATH = "reports/module3/evaluation"

MODELS = {
    "ANN": "ann_test_predictions.csv",
    "Random Forest": "random_forest_test_predictions.csv",
    "XGBoost": "xgboost_test_predictions.csv"
}

os.makedirs(BASE_PATH, exist_ok=True)


# ============================================================
# 2. ERROR ANALYSIS FUNCTION
# ============================================================

def perform_error_analysis(model_name, filename):

    print("\n" + "=" * 60)
    print(f"{model_name} ERROR ANALYSIS")
    print("=" * 60)

    df = pd.read_csv(
        os.path.join(BASE_PATH, filename)
    )

    required_columns = [
        "Actual_Risk",
        "Predicted_Risk",
        "Is_Correct"
    ]

    if not all(col in df.columns for col in required_columns):
        raise ValueError(
            f"Missing required columns in {filename}"
        )

    # --------------------------------------------------------
    # 3. IDENTIFY INCORRECT PREDICTIONS
    # --------------------------------------------------------

    df["Is_Correct"] = (
        df["Actual_Risk"] == df["Predicted_Risk"]
    )

    df["Error"] = (
        df["Actual_Risk"] != df["Predicted_Risk"]
    )

    errors = df[df["Error"]].copy()

    total_records = len(df)
    correct_predictions = df["Is_Correct"].sum()
    incorrect_predictions = len(errors)

    accuracy = correct_predictions / total_records

    error_rate = (
        incorrect_predictions / total_records
    )

    # --------------------------------------------------------
    # 4. OVERALL ERROR SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame([{
        "Model": model_name,
        "Total_Records": total_records,
        "Correct_Predictions": correct_predictions,
        "Incorrect_Predictions": incorrect_predictions,
        "Accuracy": accuracy,
        "Error_Rate": error_rate
    }])

    summary.to_csv(
        os.path.join(
            BASE_PATH,
            f"{model_name.lower().replace(' ', '_')}_error_summary.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 5. ERROR BY ACTUAL RISK CLASS
    # --------------------------------------------------------

    class_analysis = (
        df.groupby("Actual_Risk")
        .agg(
            Total_Records=("Is_Correct", "size"),
            Correct_Predictions=("Is_Correct", "sum")
        )
        .reset_index()
    )

    class_analysis["Incorrect_Predictions"] = (
        class_analysis["Total_Records"]
        - class_analysis["Correct_Predictions"]
    )

    class_analysis["Error_Rate"] = (
        class_analysis["Incorrect_Predictions"]
        / class_analysis["Total_Records"]
    )

    class_analysis.to_csv(
        os.path.join(
            BASE_PATH,
            f"{model_name.lower().replace(' ', '_')}_error_by_class.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 6. MISCLASSIFICATION PATTERNS
    # --------------------------------------------------------

    misclassification = pd.crosstab(
        df["Actual_Risk"],
        df["Predicted_Risk"],
        rownames=["Actual_Risk"],
        colnames=["Predicted_Risk"]
    )

    misclassification.to_csv(
        os.path.join(
            BASE_PATH,
            f"{model_name.lower().replace(' ', '_')}_misclassification.csv"
        )
    )

    # --------------------------------------------------------
    # 7. TOP 20 MISCLASSIFIED RECORDS
    # --------------------------------------------------------

    top_errors = errors.head(20)

    top_errors.to_csv(
        os.path.join(
            BASE_PATH,
            f"{model_name.lower().replace(' ', '_')}_top_20_errors.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------------

    print("\nOverall Summary:")
    print(summary.to_string(index=False))

    print("\nError By Actual Risk Class:")
    print(class_analysis.to_string(index=False))

    print("\nMisclassification Matrix:")
    print(misclassification)

    print("\nTop 20 Misclassified Records:")
    print(top_errors[
        ["Actual_Risk", "Predicted_Risk"]
    ].head(20).to_string(index=False))

    print("\nError analysis completed for", model_name)


# ============================================================
# 9. RUN ERROR ANALYSIS FOR ALL MODELS
# ============================================================

for model_name, filename in MODELS.items():

    perform_error_analysis(
        model_name,
        filename
    )

print("\nAll model error analyses completed!")
