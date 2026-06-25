from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "water_quality_imaginary.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)

    counts = df["qualite_eau"].value_counts().sort_index()
    print("Répartition des classes de qualité de l'eau:")
    print(counts)

    counts.plot(kind="bar")
    plt.title("Répartition fictive de la qualité de l'eau")
    plt.xlabel("Qualité")
    plt.ylabel("Nombre d'échantillons")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "water_quality_distribution.png")
    plt.close()

    zone_risk = (
        df.assign(risque=df["qualite_eau"].isin(["Mauvaise", "Dangereuse"]))
        .groupby("zone")["risque"]
        .mean()
        .sort_values(ascending=False)
    )
    print("\nTaux fictif de risque par zone:")
    print((zone_risk * 100).round(1).astype(str) + " %")
