import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yield_model.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yield_encoder.pkl")

OPTIMAL_RAIN = {
    "rice": 1100, "wheat": 450, "maize": 600, "sugarcane": 1500,
    "cotton": 700, "soybean": 700, "potato": 550, "tomato": 650,
    "onion": 550, "groundnut": 600, "banana": 1200, "mango": 900,
    "chickpea": 500, "lentil": 450, "jute": 1200, "coffee": 1100,
}

BASE_YIELDS = {
    "rice": 22, "wheat": 18, "maize": 25, "sugarcane": 300,
    "cotton": 8, "soybean": 10, "potato": 100, "tomato": 120,
    "onion": 80, "groundnut": 12, "banana": 120, "mango": 40,
    "chickpea": 8, "lentil": 7, "jute": 15, "coffee": 5,
}

class YieldPredictor:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.crop_stats = {}
        self._load_or_train()

    def _get_csv_path(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, "data", "yield.csv")

    def _load_or_train(self):
        csv_path = self._get_csv_path()
        if not os.path.exists(csv_path):
            print("[YieldPredictor] yield.csv not found.")
            return

        csv_mtime = os.path.getmtime(csv_path)
        model_mtime = os.path.getmtime(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0

        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip().str.lower()
        self._compute_crop_stats(df)

        if os.path.exists(MODEL_PATH) and model_mtime > csv_mtime:
            try:
                self.model = joblib.load(MODEL_PATH)
                self.label_encoder = joblib.load(ENCODER_PATH)
                self.is_trained = True
                print("[YieldPredictor] Loaded cached model.")
                return
            except Exception:
                pass

        self._train(df)

    def _compute_crop_stats(self, df):
        for crop, group in df.groupby("crop"):
            self.crop_stats[crop] = {
                "mean": round(group["yield"].mean(), 1),
                "min": round(group["yield"].min(), 1),
                "max": round(group["yield"].max(), 1),
                "std": round(group["yield"].std(), 1),
                "years": [2020, 2021, 2022, 2023, 2024],
                "trend": [round(v, 1) for v in group["yield"].tolist()[:5]],
            }

    def _train(self, df):
        try:
            required = {"crop", "area", "rainfall", "temperature", "humidity", "yield"}
            if not required.issubset(df.columns):
                print(f"[YieldPredictor] Missing columns: {required - set(df.columns)}")
                return

            df = df.dropna()
            df["crop_encoded"] = self.label_encoder.fit_transform(df["crop"])

            X = df[["crop_encoded", "area", "rainfall", "temperature", "humidity"]]
            y = df["yield"]

            self.model = GradientBoostingRegressor(n_estimators=150, random_state=42, learning_rate=0.08)
            self.model.fit(X, y)
            self.is_trained = True

            cv = cross_val_score(self.model, X, y, cv=min(5, len(df) // 3), scoring="r2")
            print(f"[YieldPredictor] CV R²: {cv.mean():.4f} ± {cv.std():.4f}")

            joblib.dump(self.model, MODEL_PATH)
            joblib.dump(self.label_encoder, ENCODER_PATH)
        except Exception as e:
            print(f"[YieldPredictor] Training error: {e}")

    def predict(self, crop: str, area: float, rainfall: float, temperature: float, humidity: float) -> dict:
        crop = crop.strip().lower() if crop else "wheat"

        if not self.is_trained or crop not in self.label_encoder.classes_:
            return self._rule_based(crop, area, rainfall, temperature, humidity)

        try:
            crop_encoded = self.label_encoder.transform([crop])[0]
            X = pd.DataFrame(
                [[crop_encoded, area, rainfall, temperature, humidity]],
                columns=["crop_encoded", "area", "rainfall", "temperature", "humidity"],
            )
            predicted = max(0.0, round(float(self.model.predict(X)[0]), 2))
            stats = self.crop_stats.get(crop, {})
            return {
                "yield_quintals": predicted,
                "source": "ml",
                "crop_avg": stats.get("mean", predicted),
                "crop_min": stats.get("min", 0),
                "crop_max": stats.get("max", predicted * 1.5),
                "trend_years": stats.get("years", [2020, 2021, 2022, 2023, 2024]),
                "trend_values": stats.get("trend", [predicted] * 5),
            }
        except Exception as e:
            return self._rule_based(crop, area, rainfall, temperature, humidity)

    def _rule_based(self, crop, area, rainfall, temperature, humidity):
        base = BASE_YIELDS.get(crop, 15)
        opt_rain = OPTIMAL_RAIN.get(crop, 600)
        rain_factor = min(1.2, max(0.7, rainfall / opt_rain))
        temp_factor = 1.0 if 18 <= temperature <= 35 else 0.85
        humid_factor = 1.0 if 50 <= humidity <= 85 else 0.9
        estimated = round(base * area * rain_factor * temp_factor * humid_factor, 2)
        return {
            "yield_quintals": estimated,
            "source": "rule-based",
            "crop_avg": base * area,
            "crop_min": base * area * 0.6,
            "crop_max": base * area * 1.4,
            "trend_years": [2020, 2021, 2022, 2023, 2024],
            "trend_values": [round(base * area * f, 1) for f in [0.88, 0.93, 0.90, 0.97, 1.0]],
        }

    def get_crop_stats(self, crop: str) -> dict:
        return self.crop_stats.get(crop.lower(), {})