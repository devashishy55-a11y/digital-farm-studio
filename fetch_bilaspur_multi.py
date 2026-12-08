import os
import json
import time
import requests
import pandas as pd
import ee

# 1. Google Earth Engine Initialize (Aapka 'soil-one' project)
try:
    ee.Initialize(project='soil-one')
    print("✅ GEE initialized successfully.")
except Exception as e:
    print(f"⚠️ GEE Error: {e}. Run 'earthengine authenticate' in terminal if needed.")

# 2. Bilaspur Region ke 4 Agricultural Land Coordinates (Lon, Lat)
# Note: Urban area avoid karke rural/agricultural zones select kiye gaye hain taaki SoilGrids null na de
locations = [
    {"id": "BSP_01_Takhatpur", "name": "Takhatpur Agricultural Belt", "lon": 81.8725, "lat": 22.1480},
    {"id": "BSP_02_Bilha",     "name": "Bilha Farmland",             "lon": 82.1050, "lat": 21.9850},
    {"id": "BSP_03_Masturi",   "name": "Masturi Plain",              "lon": 82.2850, "lat": 22.0520},
    {"id": "BSP_04_Kota",      "name": "Kota Foothills",             "lon": 82.0250, "lat": 22.2950}
]

# Output directories verify/create karna
BASE_DIR = os.path.expanduser("~/farm_design_studio/data")
for sub in ["soil", "weather", "terrain"]:
    os.makedirs(os.path.join(BASE_DIR, sub), exist_ok=True)


def fetch_soilgrids(loc):
    """ISRIC SoilGrids 2.0 REST API se top-soil (0-5cm) data nikalta hai"""
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {
        "lon": loc["lon"],
        "lat": loc["lat"],
        "property": ["phh2o", "soc", "nitrogen", "clay", "sand", "silt"],
        "depth": "0-5cm",
        "value": "mean"
    }
    try:
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        data = res.json()
        
        # Clean summary extract karna
        summary = {"location": loc["name"], "lon": loc["lon"], "lat": loc["lat"]}
        for layer in data.get("properties", {}).get("layers", []):
            prop_name = layer["name"]
            mean_val = layer["depths"][0]["values"]["mean"]
            summary[prop_name] = mean_val
            
        out_path = os.path.join(BASE_DIR, "soil", f"{loc['id']}_soil.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"  🌱 Soil data saved: {out_path}")
    except Exception as e:
        print(f"  ❌ SoilGrids failed for {loc['id']}: {e}")


def fetch_nasa_power(loc):
    """NASA POWER API se pichle 1 saal (2025) ka daily weather CSV nikalta hai"""
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": loc["lon"],
        "latitude": loc["lat"],
        "start": "20250101",
        "end": "20251231",
        "format": "CSV"
    }
    try:
        res = requests.get(url, params=params, timeout=25)
        res.raise_for_status()
        out_path = os.path.join(BASE_DIR, "weather", f"{loc['id']}_weather.csv")
        with open(out_path, "w") as f:
            f.write(res.text)
        print(f"  🌦️ Weather CSV saved: {out_path}")
    except Exception as e:
        print(f"  ❌ NASA POWER failed for {loc['id']}: {e}")


def fetch_gee_terrain(loc):
    """Google Earth Engine (NASADEM) se Elevation aur Slope nikalta hai"""
    try:
        point = ee.Geometry.Point([loc["lon"], loc["lat"]])
        dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        slope = ee.Terrain.slope(dem)
        
        combined = dem.addBands(slope)
        stats = combined.reduceRegion(
            reducer=ee.Reducer.first(),
            geometry=point,
            scale=30
        ).getInfo()
        
        terrain_data = {
            "location": loc["name"],
            "lon": loc["lon"],
            "lat": loc["lat"],
            "elevation_m": stats.get("elevation"),
            "slope_deg": round(stats.get("slope", 0), 2) if stats.get("slope") is not None else None
        }
        out_path = os.path.join(BASE_DIR, "terrain", f"{loc['id']}_terrain.json")
        with open(out_path, "w") as f:
            json.dump(terrain_data, f, indent=4)
        print(f"  ⛰️ Terrain JSON saved: {out_path}")
    except Exception as e:
        print(f"  ❌ GEE Terrain failed for {loc['id']}: {e}")


if __name__ == "__main__":
    print("🚀 Starting multi-point Bilaspur data ingestion...\n")
    for loc in locations:
        print(f"📍 Processing: {loc['name']} ({loc['lat']}, {loc['lon']})")
        fetch_soilgrids(loc)
        fetch_nasa_power(loc)
        fetch_gee_terrain(loc)
        print("-" * 50)
        time.sleep(1.5)  # API rate-limit se bachne ke liye short pause
    print("\n✅ All 4 locations processed! Check ~/farm_design_studio/data/")