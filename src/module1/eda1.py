from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "crop_production_features.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "module1" / "eda"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("\n========== MODULE 1 DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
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
# 3. STATISTICAL ANALYSIS
# ============================================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe())

# Save statistical summary
df.describe().to_csv(REPORT_DIR / "statistical_summary.csv")

# Save missing value summary
missing_values = df.isnull().sum().reset_index()
missing_values.columns = ["Column", "Missing_Count"]
missing_values.to_csv(
    REPORT_DIR / "missing_values_summary.csv",
    index=False
)


# ============================================================
# 4. CROP-WISE PRODUCTION (TOP 15)
# ============================================================

crop_production = (
    df.groupby("crop")["production"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

crop_production.to_csv(
    REPORT_DIR / "crop_wise_production.csv"
)

crop_production.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Top 15 Crops by Total Production")
plt.xlabel("Crop")
plt.ylabel("Production")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "crop_wise_production.png"
)
plt.close()


# ============================================================
# 5. YEAR-WISE PRODUCTION
# ============================================================

yearly_production = (
    df.groupby("crop_year")["production"]
    .sum()
    .sort_index()
)

yearly_production.to_csv(
    REPORT_DIR / "yearly_production.csv"
)

yearly_production.plot(
    figsize=(12, 5),
    marker="o"
)

plt.title("Year-wise Agricultural Production")
plt.xlabel("Year")
plt.ylabel("Production")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "yearly_production.png"
)
plt.close()


# ============================================================
# 6. SEASON-WISE PRODUCTION
# ============================================================

season_production = (
    df.groupby("season")["production"]
    .sum()
    .sort_values(ascending=False)
)

season_production.to_csv(
    REPORT_DIR / "season_wise_production.csv"
)

season_production.plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Season-wise Agricultural Production")
plt.xlabel("Season")
plt.ylabel("Production")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "seasonal_production.png"
)
plt.close()


# ============================================================
# 7. PRODUCTION DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 5))

sns.histplot(
    df["production"].dropna(),
    bins=50,
    kde=True
)

plt.title("Distribution of Agricultural Production")
plt.xlabel("Production")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "production_distribution.png"
)
plt.close()


# ============================================================
# 8. PRODUCTION OUTLIER ANALYSIS
# ============================================================

plt.figure(figsize=(10, 5))

sns.boxplot(
    x=df["production"].dropna()
)

plt.title("Production Outlier Analysis")
plt.xlabel("Production")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "production_boxplot.png"
)
plt.close()


# ============================================================
# 9. CULTIVATED AREA DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 5))

sns.histplot(
    df["area"].dropna(),
    bins=50,
    kde=True
)

plt.title("Distribution of Cultivated Area")
plt.xlabel("Cultivated Area")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "area_distribution.png"
)
plt.close()


# ============================================================
# 10. NUMERICAL FEATURE CORRELATION
# ============================================================

numeric_columns = [
    "crop_year",
    "area",
    "production",
    "crop_yield",
    "production_lag_1_observation",
    "production_lag_2_observation",
    "yield_lag_1_observation",
    "production_rolling_mean_3",
    "yield_rolling_mean_3",
    "lag_1_year_gap"
]

correlation = df[numeric_columns].corr()

correlation.to_csv(
    REPORT_DIR / "feature_correlation.csv"
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png"
)
plt.close()


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n========== MODULE 1 EDA COMPLETED ==========")
print("Reports saved in:", REPORT_DIR.resolve())
print("\nGenerated visualisations and reports successfully.")
