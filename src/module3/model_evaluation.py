from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models/module3"
CANDIDATES_PATH = MODEL_DIR / "candidate_models.joblib"
FINAL_MODEL_PATH = MODEL_DIR / "final_supply_risk_model.joblib"

REPORT_DIR = ROOT / "reports/module3/evaluation"


def main():
    if not CANDIDATES_PATH.exists():
        raise FileNotFoundError(
            "Run model_training.py before model evaluation."
        )

    artifacts = joblib.load(CANDIDATES_PATH)

    models = artifacts["models"]
    X_test = artifacts["X_test"]
    y_test = artifacts["y_test"]
    features = artifacts["features"]

    results = []
    best_name = None
    best_score = -1
    best_pipeline = None
    best_predictions = None

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for name, item in models.items():
        pipeline = item["pipeline"]
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="macro", zero_division=0
        )
        macro_f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "Macro_F1": macro_f1
        })

        print(f"\n{name}")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_pipeline = pipeline
            best_predictions = predictions

    results_df = pd.DataFrame(results).sort_values(
        "Macro_F1", ascending=False
    )

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv", index=False
    )

    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    print("\nBest model:", best_name)
    print("Best Macro F1:", round(best_score, 4))

    # Save the best model and the exact feature order it expects.
    joblib.dump({
        "model": best_pipeline,
        "features": features,
        "classes": list(best_pipeline.classes_),
        "model_name": best_name
    }, FINAL_MODEL_PATH)

    # Confusion matrix for the selected model.
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        best_predictions,
        labels=best_pipeline.classes_,
        cmap="Blues",
        xticks_rotation="vertical"
    )

    display.ax_.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "best_model_confusion_matrix.png")
    plt.close()

    print("\nFinal model saved to:", FINAL_MODEL_PATH)


if __name__ == "__main__":
    main()