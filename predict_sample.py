from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "water_quality_model.joblib"

sample = pd.DataFrame([
    {
        "ph": 7.1,
        "temperature_c": 18.0,
        "turbidite_ntu": 1.4,
        "oxygene_dissous_mg_l": 8.2,
        "nitrates_mg_l": 6.0,
        "plomb_ug_l": 2.0,
        "bacteries_coliformes_cfu_100ml": 4.0,
        "conductivite_us_cm": 430,
        "zone": "Nord",
        "saison": "Printemps",
    },
    {
        "ph": 6.1,
        "temperature_c": 25.0,
        "turbidite_ntu": 9.5,
        "oxygene_dissous_mg_l": 3.8,
        "nitrates_mg_l": 45.0,
        "plomb_ug_l": 22.0,
        "bacteries_coliformes_cfu_100ml": 260.0,
        "conductivite_us_cm": 1200,
        "zone": "Industrielle",
        "saison": "Ete",
    },
])

if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    predictions = model.predict(sample)
    probabilities = model.predict_proba(sample)

    result = sample.copy()
    result["prediction_qualite_eau"] = predictions
    result["confiance"] = probabilities.max(axis=1).round(3)
    print(result)
