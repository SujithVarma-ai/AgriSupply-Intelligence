import pandas as pd
from contextlib import redirect_stdout
from io import StringIO

from src.module1.data_utils import (
    RAW_DATA_PATH,
    REPORTS_DIR,
    standardize_columns,
    create_output_directories
)


def understand_dataset():

    create_output_directories()

    print("\n" + "=" * 60)
    print("AGRISUPPLY INTELLIGENCE")
    print("DATA UNDERSTANDING")
    print("=" * 60)

    # 1. Load dataset
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    df = standardize_columns(df)

    report = []

    def add_report(text=""):
        print(text)
        report.append(str(text))

    # 2. Dataset dimensions
    add_report("\n1. DATASET DIMENSIONS")
    add_report(f"Rows: {df.shape[0]}")
    add_report(f"Columns: {df.shape[1]}")

    # 3. Column names
    add_report("\n2. COLUMN NAMES")
    add_report(str(df.columns.tolist()))

    # 4. Data types
    add_report("\n3. DATA TYPES")
    add_report(str(df.dtypes))

    # 5. Dataset information
    add_report("\n4. DATASET INFORMATION")
    buffer = StringIO()

    with redirect_stdout(buffer):
        df.info()

    add_report(buffer.getvalue())

    # 6. Missing values
    add_report("\n5. MISSING VALUES")

    missing = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    add_report(str(missing))

    # 7. Duplicate records
    add_report("\n6. DUPLICATE RECORDS")
    add_report(
        f"Duplicate rows: {df.duplicated().sum()}"
    )

    # 8. Numerical statistics
    add_report("\n7. NUMERICAL STATISTICS")
    add_report(
        str(df.describe(include="number").T)
    )

    # 9. Categorical statistics
    add_report("\n8. CATEGORICAL STATISTICS")

    categorical = df.select_dtypes(
        include=["object", "category"]
    )

    add_report(
        str(categorical.describe().T)
    )

    # 10. Unique values
    add_report("\n9. UNIQUE VALUES")

    add_report(
        str(df.nunique().sort_values(ascending=False))
    )

    # 11. Potential outliers using IQR
    add_report("\n10. POTENTIAL NUMERICAL OUTLIERS")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:

        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = (
            (series < lower_bound) |
            (series > upper_bound)
        ).sum()

        add_report(
            f"{column}: {outlier_count} "
            f"potential outliers"
        )

    # 12. Crop and season distributions
    add_report("\n11. CROP DISTRIBUTION")

    if "crop" in df.columns:
        add_report(
            str(df["crop"].value_counts().head(20))
        )

    add_report("\n12. SEASON DISTRIBUTION")

    if "season" in df.columns:
        add_report(
            str(df["season"].value_counts())
        )

    # 13. Save report
    report_path = (
        REPORTS_DIR / "data_understanding_report.txt"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nReport saved to:", report_path)


if __name__ == "__main__":
    understand_dataset()
