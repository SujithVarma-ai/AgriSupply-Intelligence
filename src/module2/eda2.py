
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

INPUT_FILE = Path("data/processed/market_arrivals_cleaned.csv")
REPORT_DIR = Path("reports/module2/eda")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

# Standardize column names
df.columns = df.columns.str.strip()

print("\n========== MODULE 2 DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ============================================================
# 3. IDENTIFY IMPORTANT COLUMNS
# ============================================================

# Expected columns from the existing Module 2 pipeline.
# Adjust these names if your cleaned CSV uses different names.

DATE_COL = "Reported_Date"
COMMODITY_COL = "Commodity"
STATE_COL = "State"
ARRIVAL_COL = "Arrivals_Tonnes"

required_columns = [
    DATE_COL,
    COMMODITY_COL,
    STATE_COL,
    ARRIVAL_COL
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}. "
        f"Available columns: {df.columns.tolist()}"
    )

df[DATE_COL] = pd.to_datetime(
    df[DATE_COL],
    errors="coerce"
)

df[ARRIVAL_COL] = pd.to_numeric(
    df[ARRIVAL_COL],
    errors="coerce"
)

# Remove rows without essential EDA values
df = df.dropna(
    subset=[
        DATE_COL,
        COMMODITY_COL,
        STATE_COL,
        ARRIVAL_COL
    ]
)

df["Year"] = df[DATE_COL].dt.year
df["Month"] = df[DATE_COL].dt.month
df["Month_Name"] = df[DATE_COL].dt.strftime("%b")


# ============================================================
# 4. STATISTICAL ANALYSIS
# ============================================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe(include="all"))

df.describe(include="all").to_csv(
    REPORT_DIR / "statistical_summary.csv"
)

df.isnull().sum().to_csv(
    REPORT_DIR / "missing_values_summary.csv"
)


# ============================================================
# 5. COMMODITY-WISE ARRIVALS (TOP 15)
# ============================================================

commodity_arrivals = (
    df.groupby(COMMODITY_COL)[ARRIVAL_COL]
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

commodity_arrivals.to_csv(
    REPORT_DIR / "commodity_arrivals.csv"
)

commodity_arrivals.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Top 15 Commodities by Market Arrivals")
plt.xlabel("Commodity")
plt.ylabel("Total Arrivals (Tonnes)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "commodity_arrivals.png"
)
plt.close()


# ============================================================
# 6. MONTHLY ARRIVALS
# ============================================================

monthly_arrivals = (
    df.groupby("Month")[ARRIVAL_COL]
    .sum()
    .reindex(range(1, 13), fill_value=0)
)

monthly_arrivals.to_csv(
    REPORT_DIR / "monthly_arrivals.csv"
)

monthly_arrivals.plot(
    kind="line",
    marker="o",
    figsize=(12, 5)
)

plt.title("Monthly Market Arrival Trends")
plt.xlabel("Month")
plt.ylabel("Total Arrivals (Tonnes)")
plt.xticks(range(1, 13))
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "monthly_arrivals.png"
)
plt.close()


# ============================================================
# 7. STATE-WISE ARRIVALS (TOP 15)
# ============================================================

state_arrivals = (
    df.groupby(STATE_COL)[ARRIVAL_COL]
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

state_arrivals.to_csv(
    REPORT_DIR / "top_states.csv"
)

state_arrivals.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Top 15 States by Market Arrivals")
plt.xlabel("State")
plt.ylabel("Total Arrivals (Tonnes)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "top_states.png"
)
plt.close()


# ============================================================
# 8. ARRIVAL DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x=ARRIVAL_COL,
    bins=50,
    kde=True
)

plt.title("Distribution of Market Arrivals")
plt.xlabel("Arrivals (Tonnes)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "arrival_distribution.png"
)
plt.close()


# ============================================================
# 9. ARRIVAL OUTLIER ANALYSIS
# ============================================================

plt.figure(figsize=(10, 5))

sns.boxplot(
    x=df[ARRIVAL_COL]
)

plt.title("Market Arrival Outlier Analysis")
plt.xlabel("Arrivals (Tonnes)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "arrival_boxplot.png"
)
plt.close()


# ============================================================
# 10. COMMODITY-WISE ARRIVAL DISTRIBUTION
# ============================================================

top_commodities = (
    df.groupby(COMMODITY_COL)[ARRIVAL_COL]
    .sum()
    .nlargest(10)
    .index
)

commodity_df = df[
    df[COMMODITY_COL].isin(top_commodities)
]

plt.figure(figsize=(14, 7))

sns.boxplot(
    data=commodity_df,
    x=COMMODITY_COL,
    y=ARRIVAL_COL
)

plt.title("Arrival Distribution Across Top 10 Commodities")
plt.xlabel("Commodity")
plt.ylabel("Arrivals (Tonnes)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "commodity_arrival_boxplot.png"
)
plt.close()


# ============================================================
# 11. ARRIVALS OVER TIME - SCATTER PLOT
# ============================================================

plt.figure(figsize=(12, 6))

sns.scatterplot(
    data=df,
    x=DATE_COL,
    y=ARRIVAL_COL,
    alpha=0.4
)

plt.title("Market Arrivals Over Time")
plt.xlabel("Reported Date")
plt.ylabel("Arrivals (Tonnes)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "arrival_time_scatterplot.png"
)
plt.close()


# ============================================================
# 12. YEAR-WISE ARRIVALS
# ============================================================

yearly_arrivals = (
    df.groupby("Year")[ARRIVAL_COL]
    .sum()
    .sort_index()
)

yearly_arrivals.to_csv(
    REPORT_DIR / "yearly_arrivals.csv"
)

yearly_arrivals.plot(
    kind="line",
    marker="o",
    figsize=(12, 5)
)

plt.title("Year-wise Market Arrivals")
plt.xlabel("Year")
plt.ylabel("Total Arrivals (Tonnes)")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "yearly_arrivals.png"
)
plt.close()


# ============================================================
# 13. COMMODITY CONTRIBUTION - PIE CHART
# ============================================================

commodity_totals = (
    df.groupby(COMMODITY_COL)[ARRIVAL_COL]
    .sum()
    .sort_values(ascending=False)
)

top_10 = commodity_totals.head(10)

others = commodity_totals.iloc[10:].sum()

if others > 0:
    top_10.loc["Others"] = others

top_10.to_csv(
    REPORT_DIR / "commodity_contribution.csv"
)

plt.figure(figsize=(10, 8))

plt.pie(
    top_10,
    labels=top_10.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Commodity Contribution to Total Market Arrivals")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "commodity_contribution.png"
)
plt.close()


# ============================================================
# 14. NUMERICAL FEATURE CORRELATION
# ============================================================

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

if len(numeric_columns) >= 2:

    correlation = df[numeric_columns].corr()

    correlation.to_csv(
        REPORT_DIR / "feature_correlation.csv"
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Market Arrival Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "correlation_heatmap.png"
    )

    plt.close()


# ============================================================
# 15. COMPLETION
# ============================================================

print("\n========== MODULE 2 EDA COMPLETED ==========")
print("Reports saved in:", REPORT_DIR.resolve())
