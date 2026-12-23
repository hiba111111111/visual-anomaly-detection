## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Exécuter l'exploration des données |
| **PyYAML + `src.data_loader`** | Configuration YAML ; découpage train / val / test, lecture des images et masques | Charger MVTec AD (bottle, hazelnut, carpet) et les vérités terrain |
| **OpenCV – `calcHist`** | Histogramme des niveaux de gris | Décrire la distribution d'intensité de chaque image |
| **OpenCV – `compareHist` (Bhattacharyya)** | Distance entre deux histogrammes (0 = identiques) | Mesurer l'écart saine / défaut, base de référence « sans modèle » |
| **OpenCV – `resize`** (`INTER_AREA` / `INTER_NEAREST`) | Redimensionnement ; INTER_AREA moyenne les pixels (images), INTER_NEAREST garde les valeurs 0/1 (masques) | Ramener images et masques à 256×256 sans abîmer les masques |
| **OpenCV – `findContours`, `drawContours`, `cvtColor`** | Contours d'une région binaire ; conversion de couleurs | Tracer le contour des défauts sur les images |
| **scikit-learn – `roc_auc_score`** | AUROC : probabilité qu'un défaut ait un score plus élevé qu'une image saine | Évaluer la séparabilité des indicateurs simples |
| **NumPy** | Calcul sur tableaux | Statistiques (moyennes, centiles, surfaces des défauts) |
| **pandas** | Tableaux de données | Tableaux de comptage et de statistiques par catégorie |
| **Matplotlib** | Graphiques | Exemples d'images, histogrammes, répartition des défauts |
