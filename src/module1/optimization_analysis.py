import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent.parent

TRAIN_PATH = ROOT / "data/processed/splits/train.csv"
VALIDATION_PATH = ROOT / "data/processed/splits/validation.csv"

REPORT_DIR = ROOT / "reports" / "module1"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

TARGET = "production"

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_val = validation_df[FEATURES].copy()
y_val = validation_df[TARGET].copy()

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

def create_preprocessor(scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler(with_mean=False))
        )

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=5,
            sparse_output=True,
            dtype=np.float32
        ))
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# --------------------------------------------------
# 4. METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    errors = y_true - y_pred
    absolute_errors = np.abs(errors)

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # Huber loss with delta = 1.0
    delta = 1.0
    huber = np.where(
        absolute_errors <= delta,
        0.5 * errors ** 2,
        delta * (absolute_errors - 0.5 * delta)
    ).mean()

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Huber_Loss": huber
    }


# --------------------------------------------------
# 5. CATBOOST DATA PREPARATION
# --------------------------------------------------

X_train_cat = X_train.copy()
X_val_cat = X_val.copy()

for col in NUMERICAL_FEATURES:
    median_value = X_train_cat[col].median()

    X_train_cat[col] = X_train_cat[col].fillna(median_value)
    X_val_cat[col] = X_val_cat[col].fillna(median_value)

for col in CATEGORICAL_FEATURES:
    X_train_cat[col] = (
        X_train_cat[col].fillna("Unknown").astype(str)
    )
    X_val_cat[col] = (
        X_val_cat[col].fillna("Unknown").astype(str)
    )

cat_feature_indices = [
    X_train_cat.columns.get_loc(col)
    for col in CATEGORICAL_FEATURES
]


# --------------------------------------------------
# 6. PARAMETER CONFIGURATIONS
# --------------------------------------------------

experiments = {

    "linear_regression": [
        {"fit_intercept": True},
        {"fit_intercept": False}
    ],

    "decision_tree": [
        {"max_depth": 8, "min_samples_split": 10, "min_samples_leaf": 5},
        {"max_depth": 15, "min_samples_split": 10, "min_samples_leaf": 5},
        {"max_depth": 20, "min_samples_split": 10, "min_samples_leaf": 5}
    ],

    "random_forest": [
        {"n_estimators": 100, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 20},
        {"n_estimators": 200, "max_depth": None}
    ],

    "xgboost": [
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6},
        {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6}
    ],

    "lightgbm": [
        {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15},
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
        {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31}
    ],

    "catboost": [
        {"iterations": 300, "learning_rate": 0.05, "depth": 6},
        {"iterations": 500, "learning_rate": 0.05, "depth": 7},
        {"iterations": 500, "learning_rate": 0.1, "depth": 7}
    ]
}


# --------------------------------------------------
# 7. MODEL CREATION
# --------------------------------------------------

def create_model(model_name, params):

    if model_name == "linear_regression":
        return LinearRegression(**params, n_jobs=-1)

    if model_name == "decision_tree":
        return DecisionTreeRegressor(
            **params,
            random_state=RANDOM_STATE
        )

    if model_name == "random_forest":
        return RandomForestRegressor(
            **params,
            min_samples_split=10,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    if model_name == "xgboost":
        return XGBRegressor(
            **params,
            objective="reg:squarederror",
            eval_metric="rmse",
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist"
        )

    if model_name == "lightgbm":
        return LGBMRegressor(
            **params,
            objective="regression",
            max_depth=-1,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1
        )

    if model_name == "catboost":
        return CatBoostRegressor(
            **params,
            loss_function="RMSE",
            eval_metric="RMSE",
            l2_leaf_reg=3,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1
        )

    raise ValueError(f"Unknown model: {model_name}")


# --------------------------------------------------
# 8. RUN PARAMETER EXPERIMENTS
# --------------------------------------------------

results = []

for model_name, configurations in experiments.items():

    print(f"\nTraining: {model_name}")

    for experiment_number, params in enumerate(
        configurations, start=1
    ):

        start_time = time.time()

        model = create_model(model_name, params)

        if model_name == "catboost":

            model.fit(
                X_train_cat,
                y_train,
                cat_features=cat_feature_indices
            )

            train_predictions = model.predict(X_train_cat)
            val_predictions = model.predict(X_val_cat)

        else:

            preprocessor = create_preprocessor(
                scale_numeric=(model_name == "linear_regression")
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            train_predictions = pipeline.predict(X_train)
            val_predictions = pipeline.predict(X_val)

        training_time = time.time() - start_time

        train_metrics = calculate_metrics(
            y_train, train_predictions
        )

        val_metrics = calculate_metrics(
            y_val, val_predictions
        )

        result = {
            "model": model_name,
            "experiment": experiment_number,
            "parameters": json.dumps(params),
            "training_time_seconds": round(training_time, 2)
        }

        for metric, value in train_metrics.items():
            result[f"train_{metric}"] = value

        for metric, value in val_metrics.items():
            result[f"validation_{metric}"] = value

        results.append(result)

        print(
            f"Experiment {experiment_number} | "
            f"Validation MAE: {val_metrics['MAE']:,.2f} | "
            f"Validation RMSE: {val_metrics['RMSE']:,.2f} | "
            f"R2: {val_metrics['R2']:.4f}"
        )


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="validation_MAE",
    ascending=True
)

output_path = REPORT_DIR / "hyperparameter_experiments.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("HYPERPARAMETER EXPERIMENT RESULTS")
print("=" * 65)

print(
    results_df[
        [
            "model",
            "experiment",
            "validation_MAE",
            "validation_MSE",
            "validation_RMSE",
            "validation_R2",
            "validation_Huber_Loss"
        ]
    ].to_string(index=False)
)

best_result = results_df.iloc[0]

print("\nBest configuration by validation MAE:")
print("Model:", best_result["model"])
print("Parameters:", best_result["parameters"])
print("Validation MAE:", round(best_result["validation_MAE"], 2))

print("\nResults saved to:", output_path)
