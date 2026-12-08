
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CEDA_API_KEY")
BASE_URL = "https://api.ceda.ashoka.edu.in/v1"

if not API_KEY:
    raise ValueError("CEDA_API_KEY not found in .env")

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

response = requests.get(
    f"{BASE_URL}/agmarknet/commodities",
    headers=headers,
    timeout=30
)

response.raise_for_status()
result = response.json()

commodities = result.get("output", {}).get("data", [])

print("Moath/Moth-related CEDA commodities:\n")

for item in commodities:
    if "moath" in str(item).lower() or "moth" in str(item).lower():
        print(item)
