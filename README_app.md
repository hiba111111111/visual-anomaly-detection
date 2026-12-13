# Interface de démonstration (Streamlit)

Petite interface pour montrer le détecteur d'anomalies pendant la soutenance.
Elle réutilise le code du projet (`src/inference.py`, `src/features.py`) sans le modifier :
le traitement est exactement le même que pour `predict.py`.

## Installation

```bash
.venv\Scripts\activate
pip install -r requirements_app.txt
```

## Modèles

| Modèle | Fichier | Origine |
|---|---|---|
| One-Class SVM | `models/<catégorie>_detector.joblib` | détecteurs du projet (`train.py`) |
| Isolation Forest | `models_app/<catégorie>_iforest_detector.joblib` | `python save_models.py` |

`save_models.py` entraîne les Isolation Forest avec le protocole du projet : images saines uniquement,
validation croisée à 5 plis et seuil au 95e centile des scores hors-pli.
Il choisit la configuration selon le même critère synthétique que le projet, mais seulement parmi les
modèles « partagés » (un IForest pour toutes les zones). Un IForest par zone demanderait 1,2 à 5 Go de RAM.
Il faut lancer ce script une seule fois. Il utilise les caches de caractéristiques de `models/cache/`.

## Lancement

```bash
streamlit run app.py
```

Le navigateur s'ouvre sur http://localhost:8501. Dans le panneau de gauche :

1. choisir la **catégorie** (bottle, hazelnut, carpet) et le **modèle** (One-Class SVM ou Isolation Forest) ;
2. **importer une image**, ou en choisir une dans le jeu de test MVTec (`data/mvtec/<catégorie>/test`).

L'interface affiche alors :

- la décision **NORMALE** (vert) ou **ANOMALIE** (rouge), avec le score comparé au seuil ;
- l'image originale et l'image prétraitée côte à côte ;
- les histogrammes des zones (zone la plus suspecte comparée à l'image de référence) et les points ORB ;
- la carte des zones suspectes et les régions signalées (boîtes englobantes).
