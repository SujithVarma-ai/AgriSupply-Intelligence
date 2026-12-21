from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from catboost import CatBoostRegressor


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "market_arrivals_features.csv"
)

MODEL_DIR = PROJECT_ROOT / "models" / "module2"
REPORT_DIR = PROJECT_ROOT / "reports" / "module2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Reported_Date"]
)

df = df.sort_values("Reported_Date").reset_index(drop=True)

TARGET = "Arrivals_Tonnes"

CATEGORICAL_FEATURES = [
    "Commodity",
    "State",
    "District",
    "Market"
]

NUMERICAL_FEATURES = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "DayOfYear",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Rolling_Mean_3"
]

FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

df = df.dropna(subset=[TARGET]).copy()

X = df[FEATURES]
y = df[TARGET]


# --------------------------------------------------
# 3. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

dates = np.sort(df["Reported_Date"].unique())

train_end = int(len(dates) * 0.70)
validation_end = int(len(dates) * 0.85)

train_dates = dates[:train_end]
validation_dates = dates[train_end:validation_end]
test_dates = dates[validation_end:]

train_mask = df["Reported_Date"].isin(train_dates)
validation_mask = df["Reported_Date"].isin(validation_dates)
test_mask = df["Reported_Date"].isin(test_dates)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[validation_mask], y[validation_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("TRAINING RECORDS:", len(X_train))
print("VALIDATION RECORDS:", len(X_val))
print("TEST RECORDS:", len(X_test))


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, NUMERICAL_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES)
])


# --------------------------------------------------
# 5. DEFINE FIVE MODELS
# --------------------------------------------------

models = {

    "Dummy Regressor": DummyRegressor(
        strategy="mean"
    ),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        min_samples_leaf=5,
        random_state=42
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42
    ),

    "CatBoost": CatBoostRegressor(
        iterations=300,
        depth=8,
        learning_rate=0.05,
        verbose=0,
        random_seed=42
    )
}


# --------------------------------------------------
# 6. TRAIN AND VALIDATE MODELS
# --------------------------------------------------

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "Validation_MAE": mae,
        "Validation_RMSE": rmse,
        "Validation_R2": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


# --------------------------------------------------
# 7. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation_RMSE"
)

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 8. SELECT BEST MODEL
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBEST MODEL:", best_model_name)


# --------------------------------------------------
# 9. FINAL TEST EVALUATION
# --------------------------------------------------

test_predictions = best_model.predict(X_test)

test_predictions = np.maximum(test_predictions, 0)

test_results = {
    "Best_Model": best_model_name,

    "Test_MAE": float(
        mean_absolute_error(y_test, test_predictions)
    ),

    "Test_RMSE": float(
        np.sqrt(mean_squared_error(y_test, test_predictions))
    ),

    "Test_R2": float(
        r2_score(y_test, test_predictions)
    )
}

with open(REPORT_DIR / "test_metrics.json", "w") as file:
    json.dump(test_results, file, indent=4)


# --------------------------------------------------
# 10. SAVE BEST MODEL
# --------------------------------------------------

joblib.dump(
    best_model,
    MODEL_DIR / "best_market_arrival_model.pkl"
)

with open(MODEL_DIR / "best_model_info.json", "w") as file:
    json.dump(test_results, file, indent=4)


# --------------------------------------------------
# 11. SAVE TEST PREDICTIONS
# --------------------------------------------------

prediction_results = df.loc[
    test_mask,
    [
        "Commodity",
        "State",
        "District",
        "Market",
        "Reported_Date"
    ]
].copy()

prediction_results["Actual_Arrivals"] = y_test.values

prediction_results["Predicted_Arrivals"] = test_predictions

prediction_results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 12. COMPLETION
# --------------------------------------------------

print("\n===================================")
print("MODULE 2 MODEL TRAINING COMPLETED")
print("===================================")

print("\nSelected model:", best_model_name)

print("\nFinal test metrics:")

for metric, value in test_results.items():
    print(f"{metric}: {value}")

print("\nSaved model:", MODEL_DIR)
print("Saved reports:", REPORT_DIR)
