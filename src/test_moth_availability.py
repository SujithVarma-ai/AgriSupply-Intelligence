
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("CEDA_API_KEY")
BASE_URL = "https://api.ceda.ashoka.edu.in/v1"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

url = f"{BASE_URL}/agmarknet/quantities"

for commodity_id in [95, 258]:

    payload = {
        "commodity_id": commodity_id,
        "state_id": 9,
        "from_date": "2014-01-01",
        "to_date": "2025-10-31"
    }

    print(f"\nTesting commodity ID: {commodity_id}")

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=60
        )

        print("HTTP Status:", response.status_code)

        if response.status_code == 429:
            print("Rate limit reached. Stop testing.")
            break

        response.raise_for_status()

        result = response.json()
        output = result.get("output", {})

        print("API Message:", output.get("message"))
        print("Response Type:", output.get("type"))

        records = output.get("data", [])
        print("Records returned:", len(records))

        if records:
            print("Sample record:", records[0])

    except requests.RequestException as error:
        print("Request failed:", error)
        break
