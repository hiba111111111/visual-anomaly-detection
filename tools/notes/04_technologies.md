## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Analyser l'apprentissage et la sélection |
| **`src.features.compute_features`** | Caractéristiques du notebook 03 (relues depuis le cache) | Entrées des modèles |
| **`VarianceThreshold`** (scikit-learn) | Retire les caractéristiques constantes | 1re étape de la chaîne de chaque modèle |
| **`StandardScaler`** | Centre et réduit chaque caractéristique | Mettre les caractéristiques à la même échelle |
| **ACP – `PCA`** (95 % de variance) | Projection sur les axes principaux | Réduire la dimension et le bruit |
| **One-Class SVM** (noyau RBF, nu = 0,05) | Frontière autour des données saines ; hors de la frontière = anomalie | Modèle candidat, retenu pour les 3 catégories |
| **Isolation Forest** (100 arbres) | Une anomalie s'isole en peu de coupures aléatoires | Modèle candidat comparé au One-Class SVM |
| **`src.models.AnomalyDetector`** + joblib | Détecteur complet (prétraitement, modèles, seuil) sauvegardé dans `models/` | Charger le détecteur retenu par `train.py` |
| **Anomalies synthétiques** (`src.training.healthy_and_synthetic`, `src/synthetic.py`) | Tache, rayure, fissure, copier-coller de 1 à 5 % de l'image | Critère de sélection sans aucun vrai défaut |
| **Validation croisée 5 plis** (`KFold`, dans `src/training.py`) | Chaque image saine notée par un modèle qui ne l'a pas vue | Scores hors-pli, seuil = 95e centile |
| **Corrélation de Spearman** (pandas) | Corrélation des rangs | Vérifier que le critère synthétique prédit le classement au test |
| **scikit-learn – `roc_auc_score`, `confusion_matrix`, `precision_recall_fscore_support`** | AUROC, matrice de confusion, précision / rappel / F1 | Évaluer le détecteur retenu au seuil |
| **NumPy, pandas, Matplotlib** | Calcul, tableaux, graphiques | Tableaux de sélection, nuages critère / test, histogrammes de scores |
