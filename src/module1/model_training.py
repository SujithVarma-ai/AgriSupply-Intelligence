from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent.parent

SPLIT_DIR = ROOT / "data" / "processed" / "splits"
MODEL_DIR = ROOT / "models" / "module1"
REPORT_DIR = ROOT / "reports" / "module1"

TRAIN_PATH = SPLIT_DIR / "train.csv"
VALIDATION_PATH = SPLIT_DIR / "validation.csv"

TARGET = "production"
RANDOM_STATE = 42

NUMERICAL_FEATURES = [
    "crop_year",
    "area_log1p",
    "production_lag_1_observation",
    "production_lag_2_observation",
    "production_rolling_mean_3",
    "yield_lag_1_observation",
    "yield_rolling_mean_3",
    "lag_1_year_gap",
]

CATEGORICAL_FEATURES = [
    "state",
    "district",
    "season",
    "crop",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_data(path, split_name):

    if not path.exists():
        raise FileNotFoundError(
            f"{split_name} dataset not found: {path}. "
            "Run Phase 4 first."
        )

    df = pd.read_csv(path)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {split_name}: {missing_columns}"
        )

    if df[TARGET].isna().any():
        raise ValueError(
            f"{split_name} contains missing target values."
        )

    if (df[TARGET] < 0).any():
        raise ValueError(
            f"{split_name} contains negative production."
        )

    return df


# ============================================================
# 3. PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(scale_numeric=False):

    if scale_numeric:

        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    else:

        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def make_pipeline(model, scale_numeric=False):

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(scale_numeric),
            ),
            ("model", model),
        ]
    )


# ============================================================
# 4. CATBOOST DATA PREPARATION
# ============================================================

def prepare_catboost_data(X_train, X_validation):

    train = X_train.copy()
    validation = X_validation.copy()

    # Numeric imputation using training medians only.
    for column in NUMERICAL_FEATURES:

        train[column] = pd.to_numeric(
            train[column], errors="coerce"
        )

        validation[column] = pd.to_numeric(
            validation[column], errors="coerce"
        )

        median = train[column].median()

        if pd.isna(median):
            median = 0.0

        train[column] = train[column].fillna(median)
        validation[column] = validation[column].fillna(median)

    # CatBoost receives categorical values directly.
    for column in CATEGORICAL_FEATURES:

        train[column] = (
            train[column].fillna("Unknown").astype(str)
        )

        validation[column] = (
            validation[column].fillna("Unknown").astype(str)
        )

    return train, validation


# ============================================================
# 5. DEFINE EXACTLY SEVEN MODELS
# ============================================================

def build_models():

    models = {

        # MODEL 1: DUMMY REGRESSOR
        "dummy_regressor": DummyRegressor(
            strategy="mean"
        ),

        # MODEL 2: LINEAR REGRESSION
        "linear_regression": make_pipeline(
            LinearRegression(
                fit_intercept=True,
                n_jobs=-1,
            ),
            scale_numeric=True,
        ),

        # MODEL 3: DECISION TREE
        "decision_tree": make_pipeline(
            DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            )
        ),

        # MODEL 4: RANDOM FOREST
        "random_forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=200,
                criterion="squared_error",
                max_depth=20,
                min_samples_split=10,
                min_samples_leaf=3,
                max_features=0.7,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),

        # MODEL 5: XGBOOST
        "xgboost": make_pipeline(
            XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.0,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
            )
        ),

        # MODEL 6: LIGHTGBM
        "lightgbm": make_pipeline(
            LGBMRegressor(
                objective="regression",
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                min_child_samples=20,
                colsample_bytree=0.8,
                subsample=0.8,
                subsample_freq=1,
                reg_alpha=0.0,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=-1,
            )
        ),

        # MODEL 7: CATBOOST
        "catboost": CatBoostRegressor(
            iterations=500,
            learning_rate=0.05,
            depth=7,
            loss_function="RMSE",
            eval_metric="RMSE",
            l2_leaf_reg=3.0,
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        ),
    }

    return models


# ============================================================
# 6. REGRESSION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(actual, predicted)),
        "negative_predictions": int(
            np.sum(predicted < 0)
        ),
    }


# ============================================================
# 7. TRAIN AND VALIDATE
# ============================================================

def main():

    print("=" * 70)
    print("AGRISUPPLY INTELLIGENCE")
    print("PHASE 5: MODEL IMPLEMENTATION AND TRAINING")
    print("=" * 70)

    train_df = load_data(TRAIN_PATH, "Training")
    validation_df = load_data(
        VALIDATION_PATH, "Validation"
    )

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].copy()

    X_validation = validation_df[FEATURES].copy()
    y_validation = validation_df[TARGET].copy()

    print("\nTraining rows:", f"{len(train_df):,}")
    print("Validation rows:", f"{len(validation_df):,}")

    print(
        "Training years:",
        sorted(train_df["crop_year"].unique().tolist()),
    )

    print(
        "Validation years:",
        sorted(validation_df["crop_year"].unique().tolist()),
    )

    X_train_cat, X_validation_cat = prepare_catboost_data(
        X_train,
        X_validation,
    )

    models = build_models()

    results = []

    predictions = pd.DataFrame(
        {
            "actual_production": (
                y_validation.reset_index(drop=True)
            )
        }
    )

    best_model_name = None
    best_model = None
    best_mae = float("inf")

    # --------------------------------------------------------
    # TRAIN EACH MODEL
    # --------------------------------------------------------

    for name, model in models.items():

        print("\n" + "=" * 70)
        print("TRAINING:", name.upper())
        print("=" * 70)

        start_time = time.time()

        if name == "catboost":

            model.fit(
                X_train_cat,
                y_train,
                cat_features=CATEGORICAL_FEATURES,
            )

            train_pred = model.predict(X_train_cat)

            validation_pred = model.predict(
                X_validation_cat
            )

        else:

            model.fit(X_train, y_train)

            train_pred = model.predict(X_train)

            validation_pred = model.predict(
                X_validation
            )

        elapsed = time.time() - start_time

        train_metrics = calculate_metrics(
            y_train,
            train_pred,
        )

        validation_metrics = calculate_metrics(
            y_validation,
            validation_pred,
        )

        result = {
            "model": name,
            "training_time_seconds": round(elapsed, 2),
            "train_MAE": train_metrics["MAE"],
            "train_RMSE": train_metrics["RMSE"],
            "train_R2": train_metrics["R2"],
            "validation_MAE": validation_metrics["MAE"],
            "validation_RMSE": validation_metrics["RMSE"],
            "validation_R2": validation_metrics["R2"],
            "negative_validation_predictions": (
                validation_metrics["negative_predictions"]
            ),
        }

        results.append(result)

        predictions[name] = validation_pred

        model_path = MODEL_DIR / f"initial_{name}.joblib"

        joblib.dump(model, model_path)

        print(f"Train MAE: {train_metrics['MAE']:,.2f}")

        print(
            f"Validation MAE: "
            f"{validation_metrics['MAE']:,.2f}"
        )

        print(
            f"Validation RMSE: "
            f"{validation_metrics['RMSE']:,.2f}"
        )

        print(
            f"Validation R2: "
            f"{validation_metrics['R2']:.4f}"
        )

        print(f"Training time: {elapsed:.2f} seconds")
        print("Saved model:", model_path)

        # Select winner using validation MAE.
        if validation_metrics["MAE"] < best_mae:

            best_mae = validation_metrics["MAE"]
            best_model_name = name
            best_model = model

    # ========================================================
    # 8. SAVE MODEL COMPARISON
    # ========================================================

    results_df = pd.DataFrame(results).sort_values(
        by="validation_MAE",
        ascending=True,
    )

    comparison_path = REPORT_DIR / "model_comparison.csv"

    results_df.to_csv(comparison_path, index=False)

    # ========================================================
    # 9. SAVE VALIDATION PREDICTIONS
    # ========================================================

    predictions_path = (
        REPORT_DIR / "validation_predictions.csv"
    )

    predictions.to_csv(predictions_path, index=False)

    # ========================================================
    # 10. SAVE BEST INITIAL MODEL
    # ========================================================

    best_path = MODEL_DIR / "best_initial_model.joblib"

    joblib.dump(best_model, best_path)

    metadata = {
        "best_model": best_model_name,
        "selection_metric": "validation_MAE",
        "validation_MAE": float(best_mae),
        "test_data_used": False,
        "training_years": sorted(
            int(y) for y in train_df["crop_year"].unique()
        ),
        "validation_years": sorted(
            int(y) for y in validation_df["crop_year"].unique()
        ),
        "features": FEATURES,
        "target": TARGET,
    }

    metadata_path = REPORT_DIR / "best_initial_model.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    # ========================================================
    # 11. FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df[
            [
                "model",
                "validation_MAE",
                "validation_RMSE",
                "validation_R2",
                "training_time_seconds",
            ]
        ].to_string(index=False)
    )

    print("\nBest initial model:", best_model_name)
    print(f"Best validation MAE: {best_mae:,.2f}")

    print("\nGenerated files:")
    print("1.", comparison_path)
    print("2.", predictions_path)
    print("3.", best_path)
    print("4.", metadata_path)

    print("\nPhase 5 training completed.")
    print("Test dataset was NOT used.")


if __name__ == "__main__":
    main()
