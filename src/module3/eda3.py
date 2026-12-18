from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT / "data/processed/module3/supply_risk.csv"
OUTPUT_DIR = ROOT / "reports/module3/eda"


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            "Run data_preparation.py before running EDA."
        )

    df = pd.read_csv(INPUT_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nDataset shape:", df.shape)
    print("\nDataset information:")
    print(df.info())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nStatistical summary:")
    print(df.describe())

    print("\nCommodity distribution:")
    print(df["commodity"].value_counts())

    # 1. Production distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df["production"], bins=50, kde=True)
    plt.title("Agricultural Production Distribution")
    plt.xlabel("Production")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "production_distribution.png")
    plt.close()

    # 2. Market arrivals distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(df["arrivals_tonnes"], bins=50, kde=True)
    plt.title("Market Arrivals Distribution")
    plt.xlabel("Arrivals (Tonnes)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "arrival_distribution.png")
    plt.close()

    # 3. Production over time
    yearly = df.groupby("year")["production"].sum()

    plt.figure(figsize=(10, 5))
    yearly.plot(marker="o")
    plt.title("Total Agricultural Production by Year")
    plt.xlabel("Year")
    plt.ylabel("Production")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "production_yearly_trend.png")
    plt.close()

    # 4. Arrivals over time
    yearly_arrivals = df.groupby("year")["arrivals_tonnes"].sum()

    plt.figure(figsize=(10, 5))
    yearly_arrivals.plot(marker="o")
    plt.title("Total Market Arrivals by Year")
    plt.xlabel("Year")
    plt.ylabel("Arrivals (Tonnes)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "arrival_yearly_trend.png")
    plt.close()

    # 5. Commodity-level production
    commodity_production = (
        df.groupby("commodity")["production"].sum().sort_values()
    )

    plt.figure(figsize=(10, 6))
    commodity_production.plot(kind="barh")
    plt.title("Production by Commodity")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "commodity_production.png")
    plt.close()

    # 6. Correlation heatmap
    numeric = df[
        ["production", "area", "yield", "arrivals_tonnes"]
    ].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Production and Arrival Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

    print("\nEDA completed. Reports saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()