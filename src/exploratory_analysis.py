from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INPUT_FILE = Path("data/processed/market_arrivals_cleaned.csv")
REPORT_DIR = Path("reports/module2/eda")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE, parse_dates=["Reported_Date"])

# 1. Commodity-wise total arrivals
commodity_arrivals = (
    df.groupby("Commodity")["Arrivals_Tonnes"]
    .sum()
    .sort_values(ascending=False)
)

commodity_arrivals.to_csv(
    REPORT_DIR / "commodity_arrivals.csv"
)

commodity_arrivals.plot(kind="bar", figsize=(11, 5))
plt.title("Total Market Arrivals by Commodity")
plt.xlabel("Commodity")
plt.ylabel("Arrivals (Tonnes)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(REPORT_DIR / "commodity_arrivals.png")
plt.close()

# 2. Monthly arrivals
df["YearMonth"] = df["Reported_Date"].dt.to_period("M").astype(str)

monthly = (
    df.groupby("YearMonth")["Arrivals_Tonnes"]
    .sum()
)

monthly.to_csv(REPORT_DIR / "monthly_arrivals.csv")

monthly.plot(figsize=(12, 5))
plt.title("Monthly Agricultural Market Arrivals")
plt.xlabel("Month")
plt.ylabel("Arrivals (Tonnes)")
plt.tight_layout()
plt.savefig(REPORT_DIR / "monthly_arrivals.png")
plt.close()

# 3. State-wise arrivals
state_arrivals = (
    df.groupby("State")["Arrivals_Tonnes"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

state_arrivals.to_csv(REPORT_DIR / "top_states.csv")

state_arrivals.plot(kind="bar", figsize=(10, 5))
plt.title("Top 10 States by Market Arrivals")
plt.xlabel("State")
plt.ylabel("Arrivals (Tonnes)")
plt.tight_layout()
plt.savefig(REPORT_DIR / "top_states.png")
plt.close()

# 4. Basic statistical summary
df.describe(include="all").to_csv(
    REPORT_DIR / "statistical_summary.csv"
)

print("EDA COMPLETED")
print("Reports saved in:", REPORT_DIR)
