import pandas as pd

from src.module1.data_utils import (
    CLEANED_DATA_PATH,
    REPORTS_DIR,
    create_output_directories
)

from src.module1.preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor
)


TARGET_COLUMN = "production"


def prepare_data():

    create_output_directories()

    print("\n" + "=" * 60)
    print("AGRISUPPLY INTELLIGENCE")
    print("DATA PREPROCESSING PREPARATION")
    print("=" * 60)

    # 1. Load cleaned dataset
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run data cleaning first."
        )

    df = pd.read_csv(CLEANED_DATA_PATH)

    print("\nDataset loaded:", df.shape)

    # 2. Validate required columns
    required_columns = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # 3. Separate features and target
    X = df[
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
    ].copy()

    y = df[TARGET_COLUMN].copy()

    # 4. Validate target
    if y.isna().any():
        raise ValueError(
            "Target contains missing values."
        )

    if not pd.api.types.is_numeric_dtype(y):
        raise TypeError(
            "Production target must be numeric."
        )

    # 5. Inspect feature data
    print("\nFeature matrix shape:", X.shape)
    print("Target vector shape:", y.shape)

    print("\nNumerical features:")
    print(NUMERICAL_FEATURES)

    print("\nCategorical features:")
    print(CATEGORICAL_FEATURES)

    print("\nMissing values in features:")
    print(X.isnull().sum())

    print("\nTarget statistics:")
    print(y.describe())

    # 6. Build preprocessing pipeline
    preprocessor = build_preprocessor()

    print("\nPreprocessing pipeline created:")
    print(preprocessor)

    # 7. Save a feature/target schema report
    report = f"""
AGRISUPPLY INTELLIGENCE
PREPROCESSING PREPARATION REPORT

Dataset shape: {df.shape}

Feature columns:
{X.columns.tolist()}

Target column:
{TARGET_COLUMN}

Numerical features:
{NUMERICAL_FEATURES}

Categorical features:
{CATEGORICAL_FEATURES}

Feature matrix shape: {X.shape}
Target vector shape: {y.shape}

Missing values:
{X.isnull().sum().to_string()}

Target statistics:
{y.describe().to_string()}

Preprocessing pipeline:
{preprocessor}

NOTE:
The preprocessing pipeline has NOT been fitted.
It must be fitted only on training data after
the train/validation/test split.
"""

    report_path = (
        REPORTS_DIR / "preprocessing_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\nReport saved:", report_path)

    print("\nPreprocessing preparation completed!")


if __name__ == "__main__":
    prepare_data()
