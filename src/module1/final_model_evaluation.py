import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.module1.loss_functions import calculate_metrics


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "models" / "module1"
REPORT_DIR = PROJECT_ROOT / "reports" / "module1"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURES AND TARGET
# --------------------------------------------------

NUMERICAL_FEATURES = [
    "crop_year",
    "area_log1p",
    "production_lag_1_observation",
    "production_lag_2_observation",
    "production_rolling_mean_3",
    "yield_lag_1_observation",
    "yield_rolling_mean_3",
    "lag_1_year_gap"
]

CATEGORICAL_FEATURES = [
    "state",
    "district",
    "season",
    "crop"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET = "production"


# --------------------------------------------------
# 3. LOAD DATASETS
# --------------------------------------------------

print("Loading datasets...")

train_df = pd.read_csv(SPLIT_DIR / "train.csv")
validation_df = pd.read_csv(SPLIT_DIR / "validation.csv")
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

print("Training shape:", train_df.shape)
print("Validation shape:", validation_df.shape)
print("Test shape:", test_df.shape)


# --------------------------------------------------
# 4. COMBINE TRAINING + VALIDATION
# --------------------------------------------------

train_validation_df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

X_train = train_validation_df[FEATURES]
y_train = train_validation_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\nCombined training shape:", X_train.shape)
print("Test shape:", X_test.shape)


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=5,
        sparse_output=True,
        dtype=np.float32
    ))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
])


# --------------------------------------------------
# 6. SELECTED MODEL
# --------------------------------------------------

final_model = DecisionTreeRegressor(
    criterion="squared_error",
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

final_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", final_model)
])


# --------------------------------------------------
# 7. TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTraining final Decision Tree model...")

final_pipeline.fit(X_train, y_train)

print("Final model training completed.")


# --------------------------------------------------
# 8. TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating on untouched test data...")

test_predictions = final_pipeline.predict(X_test)

metrics = calculate_metrics(
    y_test,
    test_predictions,
    huber_delta=100000.0
)


# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== FINAL TEST RESULTS ==========")

for metric_name, metric_value in metrics.items():
    print(f"{metric_name}: {metric_value:,.6f}")


# --------------------------------------------------
# 10. SAVE FINAL MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "final_production_model.joblib"

joblib.dump(final_pipeline, model_path)

print("\nFinal model saved:", model_path)


# --------------------------------------------------
# 11. SAVE EVALUATION REPORT
# --------------------------------------------------

evaluation_df = pd.DataFrame([{
    "Model": "Decision Tree Regressor",
    "max_depth": 15,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    **metrics
}])

report_path = REPORT_DIR / "final_model_evaluation.csv"

evaluation_df.to_csv(report_path, index=False)

print("Evaluation report saved:", report_path)

print("\nFinal model evaluation completed successfully.")
