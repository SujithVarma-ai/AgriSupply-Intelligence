
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CEDA_API_KEY")
URL = "https://api.ceda.ashoka.edu.in/v1/agmarknet/commodities"

if not API_KEY:
    raise ValueError("CEDA_API_KEY not found in .env")

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

try:
    response = requests.get(URL, headers=headers, timeout=30)

    print("HTTP Status:", response.status_code)

    if response.status_code == 200:
        data = response.json()
        print("\nAPI connection successful!")
        print(data)

    elif response.status_code == 429:
        print("Rate limit still active. Stop and wait before retrying.")

    else:
        print("API request failed:")
        print(response.text[:1000])

except requests.RequestException as error:
    print("Connection error:", error)
