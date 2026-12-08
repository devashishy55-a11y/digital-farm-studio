import os
import json
import time
import requests

BASE_DIR = os.path.expanduser("~/farm_design_studio/data/soil")
os.makedirs(BASE_DIR, exist_ok=True)

locations = [
    {"id": "BSP_01_Takhatpur", "name": "Takhatpur Agricultural Belt", "lon": 81.8725, "lat": 22.1480},
    {"id": "BSP_02_Bilha",     "name": "Bilha Farmland",             "lon": 82.1050, "lat": 21.9850},
    {"id": "BSP_03_Masturi",   "name": "Masturi Plain",              "lon": 82.2850, "lat": 22.0520},
    {"id": "BSP_04_Kota",      "name": "Kota Foothills",             "lon": 82.0250, "lat": 22.2950}
]

def fetch_soil_with_retry(loc, retries=3):
    out_path = os.path.join(BASE_DIR, f"{loc['id']}_soil.json")
    if os.path.exists(out_path):
        print(f"⏭️ Skipping {loc['id']} (already exists)")
        return

    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {
        "lon": loc["lon"],
        "lat": loc["lat"],
        "property": ["phh2o", "soc", "nitrogen", "clay", "sand", "silt"],
        "depth": "0-5cm",
        "value": "mean"
    }

    for attempt in range(1, retries + 1):
        try:
            print(f"🌱 Fetching {loc['id']} (Attempt {attempt}/{retries})...")
            res = requests.get(url, params=params, timeout=60)
            res.raise_for_status()
            data = res.json()

            summary = {"location": loc["name"], "lon": loc["lon"], "lat": loc["lat"]}
            for layer in data.get("properties", {}).get("layers", []):
                summary[layer["name"]] = layer["depths"][0]["values"]["mean"]

            with open(out_path, "w") as f:
                json.dump(summary, f, indent=4)
            print(f"  ✅ Saved: {out_path}")
            return
        except Exception as e:
            print(f"  ⚠️ Attempt {attempt} failed: {e}")
            time.sleep(5)

if __name__ == "__main__":
    for loc in locations:
        fetch_soil_with_retry(loc)
        time.sleep(3)
