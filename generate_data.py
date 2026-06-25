from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)


def classify_water(row):
    score = 0

    if 6.5 <= row["ph"] <= 8.5:
        score += 2
    elif 6.0 <= row["ph"] <= 9.0:
        score += 1
    else:
        score -= 2

    if row["turbidite_ntu"] < 2:
        score += 2
    elif row["turbidite_ntu"] < 5:
        score += 1
    else:
        score -= 2

    if row["oxygene_dissous_mg_l"] >= 7:
        score += 2
    elif row["oxygene_dissous_mg_l"] >= 5:
        score += 1
    else:
        score -= 2

    if row["nitrates_mg_l"] < 10:
        score += 2
    elif row["nitrates_mg_l"] < 30:
        score += 1
    else:
        score -= 2

    if row["plomb_ug_l"] < 5:
        score += 2
    elif row["plomb_ug_l"] < 15:
        score += 1
    else:
        score -= 3

    if row["bacteries_coliformes_cfu_100ml"] < 10:
        score += 2
    elif row["bacteries_coliformes_cfu_100ml"] < 100:
        score += 1
    else:
        score -= 3

    if score >= 10:
        return "Excellente"
    if score >= 6:
        return "Bonne"
    if score >= 2:
        return "Moyenne"
    if score >= -3:
        return "Mauvaise"
    return "Dangereuse"


def generate_dataset(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    zones = ["Nord", "Sud", "Est", "Ouest", "Centre", "Rural", "Industrielle"]
    saisons = ["Printemps", "Ete", "Automne", "Hiver"]

    data = pd.DataFrame({
        "ph": rng.normal(7.3, 0.8, n).clip(4.5, 10.5),
        "temperature_c": rng.normal(15, 7, n).clip(0, 35),
        "turbidite_ntu": rng.gamma(2, 2, n).clip(0.1, 25),
        "oxygene_dissous_mg_l": rng.normal(7.2, 1.8, n).clip(1, 13),
        "nitrates_mg_l": rng.gamma(2.2, 7, n).clip(0, 80),
        "plomb_ug_l": rng.gamma(1.5, 4, n).clip(0, 60),
        "bacteries_coliformes_cfu_100ml": rng.gamma(1.8, 35, n).clip(0, 1000),
        "conductivite_us_cm": rng.normal(550, 220, n).clip(100, 1800),
        "zone": rng.choice(zones, n),
        "saison": rng.choice(saisons, n),
    })

    # Ajouter volontairement plus de risque dans les zones industrielles et en été.
    industrial_mask = data["zone"].eq("Industrielle")
    summer_mask = data["saison"].eq("Ete")
    data.loc[industrial_mask, "plomb_ug_l"] *= 1.8
    data.loc[industrial_mask, "conductivite_us_cm"] *= 1.25
    data.loc[summer_mask, "bacteries_coliformes_cfu_100ml"] *= 1.4
    data.loc[summer_mask, "oxygene_dissous_mg_l"] *= 0.9

    data["qualite_eau"] = data.apply(classify_water, axis=1)
    return data


if __name__ == "__main__":
    df = generate_dataset()
    output_path = DATA_DIR / "water_quality_imaginary.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset créé : {output_path}")
    print(df.head())
