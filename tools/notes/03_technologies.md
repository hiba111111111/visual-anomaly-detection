## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Exécuter l'extraction des caractéristiques |
| **`src.features.compute_features`** | Prétraitement + extraction pour train / val / test, avec cache | Calculer toutes les caractéristiques d'une catégorie |
| **NumPy – `sliding_window_view`** | Fenêtres glissantes sans copie | Découper l'image en zones (32 px, pas 16 → 225 zones ; 16 px pour hazelnut) |
| **Histogramme 16 classes, moyenne, écart-type, contraste de Michelson** | Descripteurs d'intensité et de contraste | Caractéristiques locales de chaque zone |
| **OpenCV – `Sobel`** | Gradient (contours, texture) | Énergie de contour de chaque zone |
| **Résidu à l'image de référence** | Différence entre l'image alignée et la médiane des images saines | Mettre en évidence ce qui diffère de la normale (objets alignés) |
| **ORB et SIFT** (`ORB_create`, `SIFT_create`) | Points d'intérêt et descripteurs locaux (binaire pour ORB, 128 valeurs pour SIFT) | Caractéristiques globales de l'image |
| **Sac de mots visuels (BoVW) – `MiniBatchKMeans`** (k = 64) | Regroupe les descripteurs en 64 « mots », l'image devient un histogramme de mots | Résumer les descripteurs ORB/SIFT en un vecteur de taille fixe |
| **`BFMatcher` + test de ratio de Lowe** | Appariement des descripteurs avec rejet des ambiguïtés | Part des points qui retrouvent un partenaire fiable dans l'image de référence |
| **joblib + `hashlib.md5`** | Sauvegarde sur disque, clé = empreinte de la configuration | Cache : ne recalculer les caractéristiques que si la configuration change |
| **tqdm** | Barre de progression | Suivre l'extraction |
| **scikit-learn – `roc_auc_score`** | AUROC | Pouvoir séparateur de chaque caractéristique, sans modèle |
| **NumPy, pandas, Matplotlib, `time`** | Calcul, tableaux, graphiques, chronométrage | Tableaux d'AUROC, cartes par zone, temps d'extraction |
