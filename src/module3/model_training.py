from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/module3/supply_risk_features.csv"
MODEL_DIR = ROOT / "models/module3"
CANDIDATES_PATH = MODEL_DIR / "candidate_models.joblib"

FEATURES = [
    "year",
    "production",
    "arrivals_tonnes",
    "yield",
    "production_growth",
    "arrival_growth",
    "yield_growth",
    "previous_production",
    "previous_arrivals",
    "previous_yield",
    "production_rolling_3",
    "arrivals_rolling_3"
]

TARGET = "supply_risk"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            "Run feature_engineering.py before model training."
        )

    df = pd.read_csv(INPUT_PATH)
    df = df.sort_values("year").reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET]

    years = sorted(df["year"].unique())

    if len(years) < 3:
        raise ValueError(
            "At least three distinct years are required for a chronological split."
        )

    split_index = max(1, int(len(years) * 0.8))
    split_index = min(split_index, len(years) - 1)
    split_year = years[split_index]

    train_mask = df["year"] < split_year
    test_mask = df["year"] >= split_year

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    if y_train.nunique() < 2:
        raise ValueError(
            "Training data contains fewer than two classes. "
            "Check the year split and risk-label distribution."
        )

    print("Training years:", sorted(df.loc[train_mask, "year"].unique()))
    print("Testing years:", sorted(df.loc[test_mask, "year"].unique()))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Imputation and scaling are fitted on training data only.
    preprocessing = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "ANN": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            random_state=42
        )
    }

    trained_models = {}

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        score = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )

        trained_models[name] = {
            "pipeline": pipeline,
            "macro_f1": score
        }

        print(f"{name} - Test Macro F1: {score:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "models": trained_models,
        "X_test": X_test,
        "y_test": y_test,
        "features": FEATURES,
        "split_year": split_year
    }, CANDIDATES_PATH)

    print("\nCandidate models saved to:", CANDIDATES_PATH)


if __name__ == "__main__":
    main()