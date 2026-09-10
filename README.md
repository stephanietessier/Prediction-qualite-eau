# Prédiction de la qualité de l'eau - AI for Good

Projet éducatif de machine learning avec **données imaginées** pour prédire si un échantillon d'eau est :

- `Excellente`
- `Bonne`
- `Moyenne`
- `Mauvaise`
- `Dangereuse`

> ⚠️ Ce projet est une démonstration pédagogique. Les données sont fictives et ne doivent pas être utilisées pour des décisions sanitaires réelles.

## Objectif

Aider une municipalité, une ONG ou une équipe environnementale à repérer rapidement les zones où la qualité de l'eau pourrait être préoccupante.

## Variables utilisées

Le dataset fictif contient :

- `ph`
- `temperature_c`
- `turbidite_ntu`
- `oxygene_dissous_mg_l`
- `nitrates_mg_l`
- `plomb_ug_l`
- `bacteries_coliformes_cfu_100ml`
- `conductivite_us_cm`
- `zone`
- `saison`
- `qualite_eau`

## Structure

```text
water_quality_prediction_project/
├── data/
│   └── water_quality_imaginary.csv
├── notebooks/
│   └── water_quality_colab_demo.ipynb
├── src/
│   ├── generate_data.py
│   ├── train_model.py
│   ├── predict_sample.py
│   └── app_demo.py
├── outputs/
├── models/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation locale

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/train_model.py
python src/predict_sample.py
python src/app_demo.py
```

## Utilisation dans Google Colab

1. Ouvre `notebooks/water_quality_colab_demo.ipynb`.
2. Exécute les cellules dans l'ordre.
3. Le notebook génère les données fictives, entraîne le modèle et affiche les résultats.

## Modèle utilisé

Le projet utilise un `RandomForestClassifier` de scikit-learn.

Pourquoi ?

- Facile à comprendre.
- Robuste pour un premier projet.
- Permet de voir l'importance des variables.

## Idées d'amélioration

- Ajouter une carte interactive avec les zones à risque.
- Ajouter un tableau de bord Streamlit.
- Remplacer les données imaginées par des données ouvertes réelles.
- Ajouter une détection d'anomalies.
- Ajouter une estimation du risque pour les enfants, les animaux et l'agriculture.

## Licence

Projet éducatif libre à adapter.
