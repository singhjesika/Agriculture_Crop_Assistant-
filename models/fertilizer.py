import os
import pandas as pd

N_LOW, N_HIGH = 40, 80
P_LOW, P_HIGH = 15, 30
K_LOW, K_HIGH = 20, 40

CROP_SPECIFIC = {
    "rice":      {"N": 100, "P": 50,  "K": 50,  "split": "3 splits: basal / tillering / panicle initiation"},
    "wheat":     {"N": 120, "P": 60,  "K": 40,  "split": "2 splits: basal + CRI stage top-dress"},
    "maize":     {"N": 150, "P": 60,  "K": 60,  "split": "2 splits: sowing + knee-high stage"},
    "sugarcane": {"N": 250, "P": 60,  "K": 120, "split": "3 splits: planting / 3 months / 6 months"},
    "cotton":    {"N": 120, "P": 50,  "K": 50,  "split": "2 splits: sowing + bud initiation"},
    "soybean":   {"N": 25,  "P": 60,  "K": 40,  "split": "Single basal — soybean fixes its own N"},
    "potato":    {"N": 180, "P": 90,  "K": 100, "split": "2 splits: planting + tuber initiation"},
    "tomato":    {"N": 120, "P": 80,  "K": 120, "split": "3 splits: transplant / flowering / fruiting"},
    "onion":     {"N": 100, "P": 50,  "K": 100, "split": "2 splits: planting + bulb initiation"},
    "chickpea":  {"N": 20,  "P": 60,  "K": 30,  "split": "Single basal — legume fixes nitrogen"},
    "groundnut": {"N": 20,  "P": 40,  "K": 40,  "split": "Basal only + gypsum at pegging"},
    "banana":    {"N": 200, "P": 60,  "K": 300, "split": "Monthly fertigation recommended"},
    "mango":     {"N": 100, "P": 50,  "K": 100, "split": "Pre-flowering + post-harvest"},
    "lentil":    {"N": 20,  "P": 40,  "K": 20,  "split": "Single basal dose"},
    "jute":      {"N": 80,  "P": 40,  "K": 40,  "split": "2 splits: sowing + 30 days"},
    "coffee":    {"N": 100, "P": 40,  "K": 80,  "split": "3 splits across the season"},
    "maize":     {"N": 150, "P": 60,  "K": 60,  "split": "2 splits: sowing + knee-high"},
}

DEFICIENCY_FIXES = {
    "N": {"fertilizer": "Urea (46-0-0)", "organic": "Well-decomposed FYM or green manure"},
    "P": {"fertilizer": "DAP (18-46-0) or SSP (0-16-0)", "organic": "Rock phosphate + compost"},
    "K": {"fertilizer": "MOP (0-0-60) or SOP (0-0-50)", "organic": "Wood ash or banana peel compost"},
}

def _npk_level(value, low, high):
    if value < low:
        return "low"
    if value < high:
        return "medium"
    return "high"

class FertilizerAdvisor:
    def __init__(self):
        self.data = None
        self._load_data()

    def _get_csv_path(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, "data", "fertilizer.csv")

    def _load_data(self):
        try:
            df = pd.read_csv(self._get_csv_path())
            df.columns = df.columns.str.strip().str.lower()
            for col in ["crop", "nitrogen_level", "phosphorus_level", "potassium_level"]:
                df[col] = df[col].str.strip().str.lower()
            self.data = df
            print(f"[FertilizerAdvisor] Loaded {len(df)} records.")
        except FileNotFoundError:
            print("[FertilizerAdvisor] fertilizer.csv not found — using rule-based advisor.")
        except Exception as e:
            print(f"[FertilizerAdvisor] Load error: {e}")

    def suggest(self, crop: str, nitrogen: float, phosphorus: float, potassium: float) -> dict:
        crop = crop.strip().lower() if crop else "general"
        n_lev = _npk_level(nitrogen, N_LOW, N_HIGH)
        p_lev = _npk_level(phosphorus, P_LOW, P_HIGH)
        k_lev = _npk_level(potassium, K_LOW, K_HIGH)

        csv_result = self._csv_lookup(crop, n_lev, p_lev, k_lev)
        if csv_result:
            return csv_result

        return self._rule_based(crop, nitrogen, phosphorus, potassium, n_lev, p_lev, k_lev)

    def _csv_lookup(self, crop, n_lev, p_lev, k_lev):
        if self.data is None:
            return None
        try:
            match = self.data[
                (self.data["crop"] == crop) &
                (self.data["nitrogen_level"] == n_lev) &
                (self.data["phosphorus_level"] == p_lev)
            ]
            if match.empty:
                match = self.data[
                    (self.data["crop"] == crop) &
                    (self.data["nitrogen_level"] == n_lev)
                ]
            if match.empty:
                match = self.data[self.data["crop"] == crop]
            if match.empty:
                return None

            row = match.iloc[0]
            return {
                "source": "csv",
                "fertilizer": str(row.get("fertilizer", "")),
                "npk_ratio": str(row.get("npk_ratio", "")),
                "dose_kg_per_acre": str(row.get("dosage_kg_per_acre", "")),
                "application_time": str(row.get("application_time", "")),
                "notes": str(row.get("notes", "")),
                "deficiencies": self._deficiency_list(
                    _npk_level(float(row.get("dosage_kg_per_acre", 0) or 0), N_LOW, N_HIGH),
                    n_lev, p_lev, k_lev,
                ),
            }
        except Exception as e:
            print(f"[FertilizerAdvisor] CSV lookup error: {e}")
            return None

    def _deficiency_list(self, *levels):
        return [k for k, lev in zip(["N", "P", "K"], levels) if lev == "low"]

    def _rule_based(self, crop, nitrogen, phosphorus, potassium, n_lev, p_lev, k_lev):
        fertilizers, notes = [], []

        if n_lev == "low":
            fertilizers.append("Urea (46-0-0)")
            notes.append(f"Nitrogen LOW → Apply 50–60 kg/acre Urea")
        if p_lev == "low":
            fertilizers.append("DAP (18-46-0)")
            notes.append(f"Phosphorus LOW → Apply 40 kg/acre DAP at sowing")
        if k_lev == "low":
            fertilizers.append("MOP (0-0-60)")
            notes.append(f"Potassium LOW → Apply 20 kg/acre MOP")

        crop_info = CROP_SPECIFIC.get(crop, {})
        if crop_info:
            split = crop_info.get("split", "")
        else:
            split = "Apply basal dose at sowing, top-dress at vegetative stage"

        if not fertilizers:
            fertilizers = ["NPK 20:20:20 (maintenance)"]
            notes = ["Soil NPK is balanced — apply maintenance dose only"]

        return {
            "source": "rules",
            "fertilizer": " + ".join(fertilizers),
            "npk_ratio": f"N:{n_lev} P:{p_lev} K:{k_lev}",
            "dose_kg_per_acre": crop_info.get("N", 80) if crop_info else 80,
            "application_time": split,
            "notes": " | ".join(notes),
            "deficiencies": [k for k, l in zip(["N", "P", "K"], [n_lev, p_lev, k_lev]) if l == "low"],
        }

    def get_deficiency_fixes(self, deficiencies: list) -> dict:
        return {d: DEFICIENCY_FIXES[d] for d in deficiencies if d in DEFICIENCY_FIXES}

    def get_crop_npk_requirement(self, crop: str) -> dict:
        return CROP_SPECIFIC.get(crop.lower(), {"N": 80, "P": 40, "K": 40, "split": "Apply basal at sowing"})