## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** (ipykernel) | Langage et environnement d'exécution des notebooks | Exécuter la démonstration de bout en bout |
| **PyYAML** (via `src.data_loader.load_config`) | Lecture de fichiers de configuration YAML | Charger `config.yaml` (catégories, paramètres) |
| **OpenCV** (`cv2`) | Bibliothèque de traitement d'images | Lecture des images, conversion de couleurs (`cvtColor`), et toutes les étapes internes de l'`Inspector` |
| **`src.preprocessing`** (`to_gray_resized`, `denoise`, `normalize_photometric`) | Niveaux de gris 256×256, filtre médian, normalisation photométrique | Montrer étape par étape le prétraitement d'une image |
| **`src.inference.Inspector`** | Pipeline complet : prétraitement → alignement → caractéristiques → détecteur → carte de chaleur → régions | Analyser une image et rendre le verdict (`predict`, `render`) |
| **Détecteur entraîné** (`models/<catégorie>_detector.joblib`) | One-Class SVM sur caractéristiques de zones (choisi au notebook 04), chargé avec joblib | Produire le score d'anomalie de chaque zone et de l'image |
| **`zones_to_pixels`** | Projette le score de chaque zone sur les pixels qu'elle couvre | Construire la carte d'anomalie affichée |
| **NumPy** | Calcul sur tableaux | Manipuler images, scores et cartes |
| **pandas** | Tableaux de données | Afficher la configuration retenue et relire les métriques (CSV du notebook 06) |
| **Matplotlib** | Graphiques | Afficher les images, cartes de chaleur et régions |
| **IPython.display** | Affichage riche dans Jupyter | Montrer les figures déjà produites par le notebook 06 |
