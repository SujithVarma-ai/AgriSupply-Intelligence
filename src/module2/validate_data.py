from pathlib import Path
import pandas as pd

DATA_FILE = Path("data/raw/market_arrivals.csv")
REPORT_DIR = Path("reports/module2")

EXPECTED_COLUMNS = [
    "State", "District", "Market", "Variety", "Group",
    "Arrivals_Tonnes", "Min_Price", "Max_Price",
    "Modal_Price", "Reported_Date", "Commodity"
]

REPORT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

df = pd.read_csv(DATA_FILE, dtype=str)

print("\nDATASET INFORMATION")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())

missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("\nCOMMODITY COUNTS")
print(df["Commodity"].value_counts())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:", df.duplicated().sum())

for col in ["Arrivals_Tonnes", "Min_Price", "Max_Price", "Modal_Price"]:
    values = pd.to_numeric(
        df[col].str.replace(",", "", regex=False),
        errors="coerce"
    )
    print(f"\n{col}")
    print(values.describe())

dates = pd.to_datetime(df["Reported_Date"], errors="coerce", dayfirst=True)

print("\nDATE COVERAGE")
print("Earliest:", dates.min())
print("Latest:", dates.max())
print("Invalid dates:", dates.isna().sum())

df.isnull().sum().to_csv(REPORT_DIR / "missing_values.csv")

print("\nValidation inspection completed.")
