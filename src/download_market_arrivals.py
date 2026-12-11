
import io
import time
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
import pandas as pd

COMMODITIES = [
    "Arhar (Tur-Red Gram)",
    "Black Gram (Urd Beans)",
    "Cowpea (Lobia-Karamani)",
    "Green Gram (Moong)",
    "Lentil (Masur)",
    "Maize",
    "Rice",
    "Soyabean",
    "Wheat",
]

YEARS = range(2008, 2018)

COLUMNS = [
    "State",
    "District",
    "Market",
    "Variety",
    "Group",
    "Arrivals_Tonnes",
    "Min_Price",
    "Max_Price",
    "Modal_Price",
    "Reported_Date",
]

OUTPUT_DIR = Path("data/raw")
OUTPUT_FILE = OUTPUT_DIR / "market_arrivals.csv"
TEMP_FILE = OUTPUT_DIR / "market_arrivals.tmp.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

total_files = len(COMMODITIES) * len(YEARS)
completed = 0
total_rows = 0

try:
    if TEMP_FILE.exists():
        TEMP_FILE.unlink()

    for commodity in COMMODITIES:
        for year in YEARS:
            completed += 1

            url = (
                "https://raw.githubusercontent.com/iancovert/Agmarknet/master/"
                f"{quote(commodity, safe='')}/{year}.csv"
            )

            print(
                f"[{completed}/{total_files}] "
                f"Downloading {commodity} - {year}"
            )

            try:
                with urlopen(url, timeout=90) as response:
                    content = response.read()

                df = pd.read_csv(
                    io.BytesIO(content),
                    header=None,
                    dtype=str,
                    skipinitialspace=True,
                    on_bad_lines="error",
                )

                if df.shape[1] != len(COLUMNS):
                    raise ValueError(
                        f"Expected 10 columns, found {df.shape[1]}"
                    )

                df.columns = COLUMNS
                df["Commodity"] = commodity

                df.to_csv(
                    TEMP_FILE,
                    mode="a",
                    index=False,
                    header=not TEMP_FILE.exists(),
                    encoding="utf-8",
                )

                total_rows += len(df)

                print(f"    Rows added: {len(df):,}")

            except Exception as error:
                raise RuntimeError(
                    f"Failed processing {commodity} - {year}: {error}"
                ) from error

    TEMP_FILE.replace(OUTPUT_FILE)

    size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)

    print("\nDATASET CREATED SUCCESSFULLY")
    print(f"Total files processed: {completed}")
    print(f"Total rows: {total_rows:,}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"File size: {size_mb:.2f} MB")

except Exception:
    print("\nDownload stopped. The final output was not replaced.")
    print("Check the error above before trying again.")
    raise
