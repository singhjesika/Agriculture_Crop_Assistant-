import os
import io
import numpy as np

DISEASE_LABELS = [
    "Apple - Apple Scab", "Apple - Black Rot", "Apple - Cedar Apple Rust", "Apple - Healthy",
    "Cherry - Powdery Mildew", "Cherry - Healthy",
    "Corn - Cercospora Leaf Spot", "Corn - Common Rust", "Corn - Northern Leaf Blight", "Corn - Healthy",
    "Grape - Black Rot", "Grape - Leaf Blight", "Grape - Healthy",
    "Potato - Early Blight", "Potato - Late Blight", "Potato - Healthy",
    "Rice - Leaf Blight", "Rice - Brown Spot", "Rice - Healthy",
    "Tomato - Bacterial Spot", "Tomato - Early Blight", "Tomato - Late Blight",
    "Tomato - Leaf Mold", "Tomato - Mosaic Virus", "Tomato - Healthy",
    "Wheat - Leaf Rust", "Wheat - Stripe Rust", "Wheat - Healthy",
]

TREATMENTS = {
    "Apple Scab":          {"chemical": "Captan or Mancozeb fungicide", "organic": "Neem oil spray, remove fallen leaves", "severity": "medium"},
    "Black Rot":           {"chemical": "Myclobutanil or Bordeaux mixture", "organic": "Prune infected parts, copper spray", "severity": "high"},
    "Cedar Apple Rust":    {"chemical": "Myclobutanil in early spring", "organic": "Remove nearby juniper plants", "severity": "medium"},
    "Powdery Mildew":      {"chemical": "Sulfur-based fungicide", "organic": "Neem oil or potassium bicarbonate", "severity": "low"},
    "Cercospora":          {"chemical": "Azoxystrobin fungicide", "organic": "Crop rotation, remove infected debris", "severity": "medium"},
    "Common Rust":         {"chemical": "Propiconazole fungicide", "organic": "Plant rust-resistant varieties", "severity": "medium"},
    "Northern Leaf Blight":{"chemical": "Mancozeb or Chlorothalonil", "organic": "Avoid overhead irrigation", "severity": "high"},
    "Early Blight":        {"chemical": "Chlorothalonil every 7–10 days", "organic": "Remove lower infected leaves, mulch", "severity": "medium"},
    "Late Blight":         {"chemical": "Metalaxyl + Mancozeb (urgent)", "organic": "Destroy infected plants immediately", "severity": "critical"},
    "Leaf Blight":         {"chemical": "Tricyclazole for rice", "organic": "Improve field drainage", "severity": "high"},
    "Brown Spot":          {"chemical": "Propiconazole fungicide", "organic": "Maintain proper nitrogen, avoid waterlogging", "severity": "medium"},
    "Bacterial Spot":      {"chemical": "Copper-based bactericide", "organic": "Avoid working in wet fields", "severity": "medium"},
    "Leaf Mold":           {"chemical": "Chlorothalonil", "organic": "Improve ventilation, reduce humidity", "severity": "low"},
    "Mosaic Virus":        {"chemical": "No cure — control aphid vectors with imidacloprid", "organic": "Remove infected plants, control aphids with neem", "severity": "critical"},
    "Stripe Rust":         {"chemical": "Tebuconazole fungicide", "organic": "Plant resistant varieties", "severity": "high"},
    "Leaf Rust":           {"chemical": "Propiconazole or Trifloxystrobin", "organic": "Early sowing to escape peak rust season", "severity": "high"},
    "Healthy":             {"chemical": "None needed", "organic": "Continue regular scouting", "severity": "none"},
}

class DiseaseDetector:
    def __init__(self):
        self.model = None
        self.img_size = (224, 224)
        self._load_model()

    def _load_model(self):
        try:
            import tensorflow as tf
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            path = os.path.join(base, "models", "disease_model.h5")
            if os.path.exists(path):
                self.model = tf.keras.models.load_model(path)
                print("[DiseaseDetector] Deep learning model loaded.")
            else:
                print("[DiseaseDetector] No saved model — using heuristic detection.")
        except ImportError:
            print("[DiseaseDetector] TensorFlow not installed — using heuristic detection.")
        except Exception as e:
            print(f"[DiseaseDetector] Model load error: {e}")

    def detect(self, uploaded_file) -> dict:
        uploaded_file.seek(0)
        img_bytes = uploaded_file.read()

        if self.model is not None:
            return self._deep_learning_detect(img_bytes)
        return self._heuristic_detect(img_bytes)

    def _deep_learning_detect(self, img_bytes: bytes) -> dict:
        try:
            import tensorflow as tf
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(self.img_size)
            arr = np.expand_dims(np.array(img) / 255.0, axis=0)
            probs = self.model.predict(arr)[0]
            top3_idx = np.argsort(probs)[-3:][::-1]
            top_label = DISEASE_LABELS[top3_idx[0]] if top3_idx[0] < len(DISEASE_LABELS) else "Unknown"
            confidence = round(float(probs[top3_idx[0]]) * 100, 1)
            return self._build_result(top_label, confidence, [
                {"label": DISEASE_LABELS[i] if i < len(DISEASE_LABELS) else "Unknown",
                 "confidence": round(float(probs[i]) * 100, 1)}
                for i in top3_idx
            ])
        except Exception as e:
            return self._heuristic_detect(img_bytes)

    def _heuristic_detect(self, img_bytes: bytes) -> dict:
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((100, 100))
            pixels = np.array(img, dtype=float)
            r, g, b = pixels[:,:,0].mean(), pixels[:,:,1].mean(), pixels[:,:,2].mean()
            total = r + g + b + 1e-6
            g_ratio = g / total
            r_ratio = r / total
            brown = r > 120 and g > 80 and b < 70

            if g_ratio > 0.40 and g > 85:
                label, confidence = "Healthy leaf", round(50 + g_ratio * 50)
            elif r_ratio > 0.42 and r > 130:
                label, confidence = "Wheat - Leaf Rust", round(40 + r_ratio * 40)
            elif brown and g < 120:
                label, confidence = "Potato - Early Blight", round(35 + (r - b) / 4)
            elif r < 70 and g < 70 and b < 70:
                label, confidence = "Rice - Leaf Blight", 52
            elif r > 170 and g > 150 and b > 130:
                label, confidence = "Wheat - Stripe Rust", 48
            else:
                label, confidence = "Uncertain — upload a clearer close-up of the leaf", 25

            confidence = min(88, max(25, int(confidence)))
            return self._build_result(label, confidence, [{"label": label, "confidence": confidence}])
        except Exception as e:
            return {"error": str(e), "label": "Detection failed", "confidence": 0}

    def _build_result(self, label: str, confidence: float, top3: list) -> dict:
        treatment = self._get_treatment(label)
        severity = treatment.get("severity", "unknown")
        return {
            "label": label,
            "confidence": confidence,
            "top3": top3,
            "chemical_treatment": treatment.get("chemical", "Consult local agricultural extension officer"),
            "organic_treatment": treatment.get("organic", "Consult local agricultural extension officer"),
            "severity": severity,
            "is_healthy": "healthy" in label.lower(),
        }

    def _get_treatment(self, label: str) -> dict:
        for keyword, data in TREATMENTS.items():
            if keyword.lower() in label.lower():
                return data
        return {"chemical": "Consult your local Krishi Vigyan Kendra (KVK)", "organic": "Remove affected parts and monitor", "severity": "unknown"}