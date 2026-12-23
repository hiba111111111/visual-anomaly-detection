## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Exécuter l'évaluation finale |
| **`src.evaluation.evaluate_detector`** | Scores du détecteur retenu sur le test, métriques image et pixel | Calculer toutes les métriques finales |
| **Détecteur entraîné** (One-Class SVM, joblib) | Modèle retenu au notebook 04 | Modèle évalué |
| **AUROC, AP (`average_precision_score`), précision, rappel, F1** (scikit-learn) | Qualité de la détection, avec et sans seuil | Métriques au niveau image |
| **scikit-learn – `roc_curve`** | Taux de vrais positifs selon le taux de fausses alarmes | Tracer les courbes ROC |
| **scikit-learn – `confusion_matrix`** | Comptage vrais / faux positifs et négatifs | Matrice de confusion au seuil du détecteur |
| **AUROC pixel et IoU** (cartes lissées par `GaussianBlur`) | Séparation pixel par pixel ; recouvrement région prédite / défaut réel | Évaluer la localisation |
| **Étude d'ablation** (`src.evaluation.run_ablation`, via `evaluate.py`) | Retirer un élément du pipeline à la fois et mesurer la perte | Montrer l'apport du médian, de la normalisation, de l'alignement et de la taille des zones |
| **NumPy** (`default_rng`) | Calcul ; décalage aléatoire reproductible | Nuages de points des scores |
| **pandas** | Tableaux de données | Relire les CSV d'ablation et de comparaisons, tableaux finaux |
| **OpenCV, Matplotlib** | Traitement d'images, graphiques | Exemples de localisation, ROC, ablation |
