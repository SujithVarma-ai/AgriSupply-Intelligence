import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

df = pd.read_csv("data/processed/supply_risk_features.csv")

print("Dataset shape:", df.shape)


# ============================================================
# 2. LOAD PREPROCESSING OBJECTS
# ============================================================

label_encoder = joblib.load("models/module3/label_encoder.pkl")
scaler = joblib.load("models/module3/scaler.pkl")

feature_columns = joblib.load(
    "models/module3/feature_columns.pkl"
)

numeric_cols = joblib.load(
    "models/module3/numeric_columns.pkl"
)

categorical_cols = joblib.load(
    "models/module3/categorical_columns.pkl"
)

numeric_medians = joblib.load(
    "models/module3/numeric_medians.pkl"
)


# ============================================================
# 3. RECREATE CHRONOLOGICAL TEST SPLIT
# ============================================================

years = sorted(df["crop_year"].unique())

train_end = int(len(years) * 0.70)
val_end = int(len(years) * 0.80)

train_years = years[:train_end]
test_years = years[val_end:]

train_mask = df["crop_year"].isin(train_years)
test_mask = df["crop_year"].isin(test_years)

X_test = df.loc[test_mask].drop(
    columns=["supply_risk"]
).copy()

y_test = df.loc[test_mask, "supply_risk"]

# Preserve original test records for prediction reports
test_details = X_test.copy().reset_index(drop=True)

print("\nTraining years:", min(train_years), "to", max(train_years))
print("Testing years:", min(test_years), "to", max(test_years))
print("Test samples:", len(X_test))


# ============================================================
# 4. HANDLE MISSING AND INFINITE VALUES
# ============================================================

X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

for col in numeric_cols:
    X_test[col] = X_test[col].fillna(
        numeric_medians[col]
    )

for col in categorical_cols:
    X_test[col] = X_test[col].fillna("Unknown")


# ============================================================
# 5. ONE-HOT ENCODING
# ============================================================

X_test = pd.get_dummies(X_test)

X_test = X_test.reindex(
    columns=feature_columns,
    fill_value=0
)


# ============================================================
# 6. PREPARE MODEL INPUTS
# ============================================================

X_test_unscaled = X_test.to_numpy(dtype=np.float32)

X_test_scaled = scaler.transform(X_test)

y_test_encoded = label_encoder.transform(y_test)

X_test_tensor = torch.tensor(
    X_test_scaled,
    dtype=torch.float32
)


# ============================================================
# 7. ANN ARCHITECTURE
# ============================================================

class SupplyRiskANN(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 8. EVALUATION AND PREDICTION SAVING
# ============================================================

os.makedirs(
    "reports/module3/evaluation",
    exist_ok=True
)

results = []


def evaluate_model(model_name, predictions):

    accuracy = accuracy_score(
        y_test_encoded,
        predictions
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print("\nAccuracy:", round(accuracy, 4))

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test_encoded,
            predictions,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test_encoded,
        predictions,
        labels=np.arange(len(label_encoder.classes_))
    )

    print("\nConfusion Matrix:")
    print(cm)

    # Save confusion matrix image
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    plt.xlabel("Predicted Risk")
    plt.ylabel("Actual Risk")
    plt.title(f"Module 3 - {model_name} Confusion Matrix")

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        f"reports/module3/evaluation/{filename}"
    )

    plt.close()

    # --------------------------------------------------------
    # SAVE ACTUAL AND PREDICTED CLASSES
    # --------------------------------------------------------

    actual_labels = label_encoder.inverse_transform(
        y_test_encoded
    )

    predicted_labels = label_encoder.inverse_transform(
        np.asarray(predictions, dtype=int)
    )

    prediction_df = test_details.copy()

    prediction_df["Actual_Risk"] = actual_labels
    prediction_df["Predicted_Risk"] = predicted_labels

    prediction_df["Is_Correct"] = (
        prediction_df["Actual_Risk"]
        == prediction_df["Predicted_Risk"]
    )

    prediction_filename = (
        model_name.lower().replace(" ", "_")
        + "_test_predictions.csv"
    )

    prediction_df.to_csv(
        f"reports/module3/evaluation/{prediction_filename}",
        index=False
    )

    print("\nPrediction report saved:", prediction_filename)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy
    })


# ============================================================
# 9. EVALUATE ANN
# ============================================================

print("\nLoading ANN model...")

ann_model = SupplyRiskANN(
    X_test_tensor.shape[1]
)

ann_model.load_state_dict(
    torch.load(
        "models/module3/supply_risk_ann.pth",
        map_location="cpu",
        weights_only=True
    )
)

ann_model.eval()

with torch.no_grad():

    outputs = ann_model(X_test_tensor)

    ann_predictions = torch.argmax(
        outputs,
        dim=1
    ).numpy()

evaluate_model(
    "ANN",
    ann_predictions
)


# ============================================================
# 10. EVALUATE RANDOM FOREST
# ============================================================

print("\nLoading Random Forest model...")

with open(
    "models/module3/supply_risk_random_forest.pkl",
    "rb"
) as file:

    rf_model = pickle.load(file)

rf_predictions = rf_model.predict(
    X_test_unscaled
)

evaluate_model(
    "Random Forest",
    rf_predictions
)


# ============================================================
# 11. EVALUATE XGBOOST
# ============================================================

print("\nLoading XGBoost model...")

with open(
    "models/module3/supply_risk_xgboost.pkl",
    "rb"
) as file:

    xgb_model = pickle.load(file)

xgb_predictions = xgb_model.predict(
    X_test_scaled
)

evaluate_model(
    "XGBoost",
    xgb_predictions
)


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

comparison_df = pd.DataFrame(results)

comparison_df = comparison_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format
        }
    )
)

comparison_df.to_csv(
    "reports/module3/evaluation/model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully!")
print("\nAll model evaluations completed!")
