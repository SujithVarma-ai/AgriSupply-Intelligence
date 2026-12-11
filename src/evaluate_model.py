from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

REPORT_DIR = Path("reports/module2")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = REPORT_DIR / "test_predictions.csv"


# --------------------------------------------------
# 2. LOAD TEST PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

actual = df["Actual_Arrivals"]
predicted = df["Predicted_Arrivals"]


# --------------------------------------------------
# 3. EVALUATION METRICS
# --------------------------------------------------

mae = mean_absolute_error(actual, predicted)

rmse = mean_squared_error(
    actual,
    predicted
) ** 0.5

r2 = r2_score(actual, predicted)

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2)
}


# --------------------------------------------------
# 4. SAVE METRICS
# --------------------------------------------------

with open(REPORT_DIR / "final_evaluation.json", "w") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 5. ACTUAL VS PREDICTED PLOT
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    actual,
    predicted,
    alpha=0.4
)

max_value = max(actual.max(), predicted.max())

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--"
)

plt.xlabel("Actual Arrivals (Tonnes)")
plt.ylabel("Predicted Arrivals (Tonnes)")
plt.title("Actual vs Predicted Market Arrivals")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. RESIDUAL DISTRIBUTION
# --------------------------------------------------

residuals = actual - predicted

plt.figure(figsize=(9, 6))

plt.hist(
    residuals,
    bins=40
)

plt.xlabel("Residuals (Tonnes)")
plt.ylabel("Frequency")
plt.title("Market Arrival Prediction Errors")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "residual_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. COMPLETION
# --------------------------------------------------

print("\n===================================")
print("MODULE 2 EVALUATION COMPLETED")
print("===================================")

print("\nEvaluation Metrics:")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nGenerated files:")
print("- final_evaluation.json")
print("- actual_vs_predicted.png")
print("- residual_distribution.png")
