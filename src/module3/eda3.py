
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/supply_risk.csv"
OUTPUT_DIR = ROOT / "reports/module3/eda"


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Module 3 dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dataset overview
    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDataset information:")
    df.info()

    # 2. Missing values
    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    # 3. Statistical summary
    print("\n========== STATISTICAL SUMMARY ==========")
    print(df.describe())

    # 4. Crop distribution
    print("\n========== TOP CROPS ==========")
    print(df["crop"].value_counts().head(15))

    # 5. Season distribution
    print("\n========== SEASON DISTRIBUTION ==========")
    print(df["season"].value_counts())

    # 6. Production distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df["production"], bins=50, kde=True)
    plt.title("Agricultural Production Distribution")
    plt.xlabel("Production")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "production_distribution.png")
    plt.close()

    # 7. Yield distribution
    plt.figure(figsize=(10, 5))
    sns.histplot(df["yield"].dropna(), bins=50, kde=True)
    plt.title("Agricultural Yield Distribution")
    plt.xlabel("Yield")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "yield_distribution.png")
    plt.close()

    # 8. Production trend over years
    yearly_production = (
        df.groupby("crop_year")["production"].sum()
    )

    plt.figure(figsize=(10, 5))
    yearly_production.plot(marker="o")
    plt.title("Agricultural Production Trend")
    plt.xlabel("Crop Year")
    plt.ylabel("Total Production")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "production_yearly_trend.png")
    plt.close()

    # 9. Average yield by season
    season_yield = (
        df.groupby("season")["yield"].mean().sort_values()
    )

    plt.figure(figsize=(10, 5))
    season_yield.plot(kind="bar")
    plt.title("Average Yield by Season")
    plt.xlabel("Season")
    plt.ylabel("Average Yield")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "season_yield_comparison.png")
    plt.close()

    # 10. Top 10 crops by production
    crop_production = (
        df.groupby("crop")["production"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    crop_production.sort_values().plot(kind="barh")
    plt.title("Top 10 Crops by Total Production")
    plt.xlabel("Total Production")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_crops_production.png")
    plt.close()

    # 11. Correlation heatmap
    numeric_columns = [
        "area",
        "production",
        "yield",
        "previous_yield",
        "production_rolling_mean_prev_3"
    ]

    correlation = df[numeric_columns].corr()

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Agricultural Feature Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

    # 12. Production vs Yield
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="yield",
        y="production",
        alpha=0.4
    )
    plt.title("Production vs Yield")
    plt.xlabel("Yield")
    plt.ylabel("Production")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "production_vs_yield.png")
    plt.close()

    print("\nEDA completed successfully.")
    print("Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
