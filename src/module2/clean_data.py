from pathlib import Path
import pandas as pd

INPUT_FILE = Path("data/raw/market_arrivals.csv")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "market_arrivals_cleaned.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE, dtype=str)

# Remove unnecessary spaces
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Convert numeric columns
numeric_columns = [
    "Arrivals_Tonnes",
    "Min_Price",
    "Max_Price",
    "Modal_Price"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].str.replace(",", "", regex=False),
        errors="coerce"
    )

# Convert reported date
df["Reported_Date"] = pd.to_datetime(
    df["Reported_Date"],
    format="%d %b %Y",
    errors="coerce"
)

# Remove records without essential information
df = df.dropna(
    subset=[
        "Commodity",
        "State",
        "District",
        "Market",
        "Reported_Date",
        "Arrivals_Tonnes"
    ]
)

# Remove negative arrivals
df = df[df["Arrivals_Tonnes"] >= 0]

# Remove exact duplicate records
df = df.drop_duplicates()

# Save cleaned dataset
df = df.sort_values(["Commodity", "Reported_Date"])

df.to_csv(OUTPUT_FILE, index=False)

print("DATA CLEANING COMPLETED")
print("Final shape:", df.shape)
print("Saved to:", OUTPUT_FILE)
print("\nRemaining missing values:")
print(df.isnull().sum())
