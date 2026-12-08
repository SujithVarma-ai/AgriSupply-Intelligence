import os
import re
import sys
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CEDA_API_KEY")
API_URL = "https://api.ceda.ashoka.edu.in/v1/agmarknet/commodities"

INPUT_FILE = "data/processed/crop_production_cleaned.csv"
OUTPUT_FILE = "data/raw/module2_commodity_mapping.csv"

if not API_KEY:
    raise ValueError("CEDA_API_KEY not found in .env")


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


# Only food-grain crops present in Module 1
FOOD_GRAINS = {
    "Paddy": "Cereal",
    "Rice": "Cereal",
    "Wheat": "Cereal",
    "Maize": "Cereal",
    "Jowar": "Cereal",
    "Bajra": "Cereal",
    "Barley": "Cereal",
    "Ragi": "Millet",
    "Small millets": "Millet",
    "Samai": "Millet",
    "Korra": "Millet",
    "Varagu": "Millet",
    "Other Cereals & Millets": "Millet",
    "Arhar/Tur": "Pulse",
    "Blackgram": "Pulse",
    "Cowpea(Lobia)": "Pulse",
    "Gram": "Pulse",
    "Horse-gram": "Pulse",
    "Khesari": "Pulse",
    "Lentil": "Pulse",
    "Masoor": "Pulse",
    "Moong(Green Gram)": "Pulse",
    "Moth": "Pulse",
    "Other Rabi pulses": "Pulse",
    "Other Kharif pulses": "Pulse",
    "Peas & beans (Pulses)": "Pulse",
    "Rajmash Kholar": "Pulse",
    "Ricebean (nagadal)": "Pulse",
    "Urad": "Pulse",
    "other misc. pulses": "Pulse",
    "Lab-Lab": "Pulse",
}

# Explicit name differences between the two datasets
ALIASES = {
    "Paddy": ["Paddy (Dhan) (Common)"],
    "Gram": ["Bengal Gram (Gram) (Whole)"],
    "Blackgram": ["Black Gram (Urd Beans) (Whole)"],
    "Moong(Green Gram)": ["Green Gram (Moong) (Whole)"],
    "Cowpea(Lobia)": ["Cowpea (Lobia/Karamani)"],
    "Horse-gram": ["Kulthi(Horse Gram)"],
    "Lentil": ["Lentil (Masur) (Whole)"],
    "Masoor": ["Lentil (Masur) (Whole)"],
    "Bajra": ["Bajra (Pearl Millet/Cumbu)"],
    "Barley": ["Barley (Jau)"],
    "Ragi": ["Ragi (Finger Millet)"],
    "Moth": ["Moath Dal"],
    "Jowar": ["Jowar(Sorghum)"],
    "Samai": ["Same/Savi"],
    "Korra": ["Foxtail Millet(Navane)"],
    "Varagu": ["Kodo Millet(Varagu)"],
    "Arhar/Tur": ["Arhar (Tur/Red Gram)(Whole)"],
}


# Read Module 1 crop names
df = pd.read_csv(INPUT_FILE)

if "crop" not in df.columns:
    raise ValueError("crop column not found in Module 1 dataset.")

module1_crops = set(df["crop"].dropna().astype(str).str.strip())

selected_crops = [
    crop for crop in FOOD_GRAINS
    if crop in module1_crops
]

print("Food-grain crops found in Module 1:", len(selected_crops))


# Fetch CEDA commodity master list
headers = {"Authorization": f"Bearer {API_KEY}"}

try:
    response = requests.get(API_URL, headers=headers, timeout=30)
    response.raise_for_status()
except requests.RequestException as error:
    print("CEDA API request failed:", error)
    sys.exit(1)

payload = response.json()
commodities = payload.get("output", {}).get("data", [])

if not commodities:
    raise ValueError("No commodity records returned by CEDA.")

# Identify API field names
first = commodities[0]
id_key = next(
    (k for k in first if k.lower() in ["commodity_id", "id"]),
    None
)
name_key = next(
    (k for k in first if k.lower() in ["commodity_name", "name"]),
    None
)

if not id_key or not name_key:
    print("Unexpected CEDA response fields:", list(first.keys()))
    raise ValueError("Could not identify commodity ID and name fields.")

ceda_lookup = {
    normalize(item[name_key]): item
    for item in commodities
}


# Match Module 1 crops with CEDA
results = []

for crop in selected_crops:
    possible_names = [crop] + ALIASES.get(crop, [])

    matches = []
    for name in possible_names:
        item = ceda_lookup.get(normalize(name))
        if item and item not in matches:
            matches.append(item)

    if len(matches) == 1:
        item = matches[0]
        results.append({
            "module1_crop": crop,
            "category": FOOD_GRAINS[crop],
            "ceda_commodity": item[name_key],
            "ceda_id": item[id_key],
            "status": "MATCHED",
        })

    elif len(matches) > 1:
        results.append({
            "module1_crop": crop,
            "category": FOOD_GRAINS[crop],
            "ceda_commodity": "; ".join(
                str(item[name_key]) for item in matches
            ),
            "ceda_id": "; ".join(
                str(item[id_key]) for item in matches
            ),
            "status": "AMBIGUOUS - REVIEW",
        })

    else:
        results.append({
            "module1_crop": crop,
            "category": FOOD_GRAINS[crop],
            "ceda_commodity": "",
            "ceda_id": "",
            "status": "NOT FOUND - REVIEW",
        })


result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT_FILE, index=False)

print("\nCommodity mapping completed.")
print("Total candidates:", len(result_df))
print("Matched:", (result_df["status"] == "MATCHED").sum())
print("Needs review:", (result_df["status"] != "MATCHED").sum())
print("Saved to:", OUTPUT_FILE)

print("\nMapping results:")
print(result_df.to_string(index=False))
