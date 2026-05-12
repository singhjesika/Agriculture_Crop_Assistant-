import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_model.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_encoder.pkl")

RULE_BASED_MAP = [
    (lambda N, P, K, t, h, ph, r: t > 28 and h > 78 and r > 180, "rice"),
    (lambda N, P, K, t, h, ph, r: t < 22 and h < 65 and r < 110, "wheat"),
    (lambda N, P, K, t, h, ph, r: t > 24 and N > 70 and r > 70, "maize"),
    (lambda N, P, K, t, h, ph, r: r > 140 and h > 70, "sugarcane"),
    (lambda N, P, K, t, h, ph, r: K > 38 and ph > 6.0 and r < 80, "cotton"),
    (lambda N, P, K, t, h, ph, r: t > 24 and ph < 6.5 and r > 55, "soybean"),
    (lambda N, P, K, t, h, ph, r: t < 24 and ph > 6.2 and r < 75, "chickpea"),
    (lambda N, P, K, t, h, ph, r: r > 90 and t > 34, "banana"),
    (lambda N, P, K, t, h, ph, r: r > 80 and t > 28 and ph < 6.0, "mango"),
]

class CropRecommender:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self._load_or_train()

    def _get_csv_path(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, "data", "crop_recommendation.csv")

    def _load_or_train(self):
        csv_path = self._get_csv_path()
        if not os.path.exists(csv_path):
            print("[CropRecommender] crop_recommendation.csv not found.")
            return

        csv_mtime = os.path.getmtime(csv_path)
        model_mtime = os.path.getmtime(MODEL_PATH) if os.path.exists(MODEL_PATH) else 0

        if os.path.exists(MODEL_PATH) and model_mtime > csv_mtime:
            try:
                self.model = joblib.load(MODEL_PATH)
                self.label_encoder = joblib.load(ENCODER_PATH)
                self.is_trained = True
                print("[CropRecommender] Loaded cached model.")
                return
            except Exception:
                pass

        self._train(csv_path)

    def _train(self, csv_path):
        try:
            df = pd.read_csv(csv_path)
            X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
            y = self.label_encoder.fit_transform(df["label"])

            self.model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            self.model.fit(X, y)
            self.is_trained = True

            cv_scores = cross_val_score(self.model, X, y, cv=min(5, len(df) // len(df["label"].unique())), scoring="accuracy")
            print(f"[CropRecommender] CV Accuracy: {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

            joblib.dump(self.model, MODEL_PATH)
            joblib.dump(self.label_encoder, ENCODER_PATH)
        except Exception as e:
            print(f"[CropRecommender] Training error: {e}")

    def predict(self, N, P, K, temperature, humidity, ph, rainfall):
        if not self.is_trained:
            return self._rule_based_predict(N, P, K, temperature, humidity, ph, rainfall)

        try:
            input_df = pd.DataFrame(
                [[N, P, K, temperature, humidity, ph, rainfall]],
                columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
            )
            probs = self.model.predict_proba(input_df)[0]
            top3_idx = np.argsort(probs)[-3:][::-1]
            top3_crops = self.label_encoder.inverse_transform(top3_idx)
            top3_probs = probs[top3_idx]

            return {
                "best_crop": top3_crops[0].capitalize(),
                "confidence": round(float(top3_probs[0]) * 100, 1),
                "top3": [
                    {"crop": c.capitalize(), "probability": round(float(p) * 100, 1)}
                    for c, p in zip(top3_crops, top3_probs)
                ],
            }
        except Exception as e:
            return self._rule_based_predict(N, P, K, temperature, humidity, ph, rainfall)

    def _rule_based_predict(self, N, P, K, temperature, humidity, ph, rainfall):
        for rule, crop in RULE_BASED_MAP:
            if rule(N, P, K, temperature, humidity, ph, rainfall):
                return {"best_crop": crop.capitalize(), "confidence": 55.0, "top3": [{"crop": crop.capitalize(), "probability": 55.0}]}
        return {"best_crop": "Wheat", "confidence": 40.0, "top3": [{"crop": "Wheat", "probability": 40.0}]}

    def get_soil_health_score(self, N, P, K, ph):
        n_score = min(100, max(0, (N / 120) * 100))
        p_score = min(100, max(0, (P / 60) * 100))
        k_score = min(100, max(0, (K / 60) * 100))
        ph_score = 100 if 6.0 <= ph <= 7.5 else max(0, 100 - abs(ph - 6.75) * 30)
        return round((n_score + p_score + k_score + ph_score) / 4, 1)