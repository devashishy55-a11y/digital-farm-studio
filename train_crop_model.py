import json
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load Crop Dataset & Train Random Forest
df = pd.read_csv("data/crops/Crop_recommendation.csv")
X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model Trained! Test Accuracy: {acc * 100:.2f}%")

with open("models/crop_rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

# 2. Load Real Bilaspur Soil & Weather Data for Live Inference
with open("data/soil/bilaspur_soil.json") as f:
    soil = json.load(f)["properties"]["layers"]

ph_val = next(l["depths"][0]["values"]["mean"] for l in soil if l["name"] == "phh2o") / 10.0
n_val = next(l["depths"][0]["values"]["mean"] for l in soil if l["name"] == "nitrogen") * 0.5  # scaled proxy

weather_df = pd.read_csv("data/weather/bilaspur_nasa_power.csv", skiprows=12)
avg_temp = weather_df["T2M"].mean()
annual_rain = weather_df.groupby("YEAR")["PRECTOTCORR"].sum().mean()

sample_farm = pd.DataFrame([{
    "N": n_val, "P": 42.0, "K": 43.0,
    "temperature": avg_temp, "humidity": 68.0,
    "ph": ph_val, "rainfall": annual_rain / 5.0  # seasonal Kharif window
}])

probs = model.predict_proba(sample_farm)[0]
top3_idx = probs.argsort()[-3:][::-1]
print(f"\nTop-3 Recommended Crops for Bilaspur Plot (pH: {ph_val}, Temp: {avg_temp:.1f}°C, Seasonal Rain: {annual_rain/5.0:.1f}mm):")
for idx in top3_idx:
    print(f" - {model.classes_[idx].capitalize()}: {probs[idx]*100:.1f}% suitability")
