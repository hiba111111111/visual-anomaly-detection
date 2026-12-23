## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Exécuter l'inférence sur le test |
| **`src.inference.Inspector`** | Pipeline complet d'analyse d'une image à partir de son fichier | Prédire chaque image de test (`predict`) |
| **Détecteur entraîné** (One-Class SVM, joblib) | Modèle retenu au notebook 04 | Score des zones et score de l'image |
| **OpenCV – `warpAffine`, `invertAffineTransform`, `GaussianBlur`** | Alignement, retour au repère d'origine, lissage | Carte de chaleur lisse superposée à l'image d'origine |
| **OpenCV – `findContours`, `boundingRect`, `contourArea`, `moments`** | Composantes de la carte seuillée, boîte, surface, centre | Extraire et décrire les régions anormales |
| **OpenCV – `rectangle`, `putText`, `drawContours`** + `render` | Dessin sur l'image | Image de résultat (régions encadrées, vérité terrain) |
| **`src.features.compute_features`** | Caractéristiques en cache | Vérifier que l'Inspector redonne les mêmes scores que le pipeline d'apprentissage |
| **tqdm** | Barre de progression | Suivre l'analyse des images de test |
| **`subprocess` + `predict.py`** | Lancer un programme externe | Tester l'outil en ligne de commande |
| **`time`** | Chronométrage | Temps d'inférence par image |
| **NumPy, pandas, Matplotlib** | Calcul, tableaux, graphiques | Tableaux de prédictions et galeries de résultats |
