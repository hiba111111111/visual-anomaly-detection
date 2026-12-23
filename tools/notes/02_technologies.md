## Technologies et modèles utilisés dans ce notebook

*Uniquement ce que ce notebook utilise (directement ou à travers les modules `src/` qu'il appelle). Versions : `requirements.txt`, Python 3.12.10.*

| Technologie / modèle | Explication brève | Rôle dans ce notebook |
|---|---|---|
| **Python 3.12 + Jupyter** | Langage et environnement d'exécution | Exécuter les expériences de prétraitement |
| **`src.data_loader`** (PyYAML) | Configuration et chargement des images | Fournir les images saines et de test |
| **OpenCV – filtres** `blur`, `GaussianBlur`, `medianBlur`, `bilateralFilter` | Moyenneur, gaussien, médian, bilatéral | Comparer le débruitage (expérience A) |
| **NumPy – `default_rng`** | Générateur aléatoire à graine fixe | Ajouter un bruit « poivre et sel » reproductible |
| **scikit-image – PSNR et SSIM** | PSNR : erreur en dB ; SSIM : similarité de structure (1 = identique) | Noter chaque filtre par rapport à l'image propre |
| **OpenCV – `equalizeHist`, `createCLAHE`** + z-score / min-max (NumPy) | Égalisation globale, égalisation locale limitée, centrage-réduction, étirement | Comparer les normalisations photométriques (expérience B) |
| **OpenCV – `compareHist` (Bhattacharyya), `calcHist`** | Distance entre histogrammes | Distance de chaque image à l'histogramme moyen d'apprentissage, pour chaque normalisation |
| **ORB + `BFMatcher` (Hamming) + test de Lowe + RANSAC** (`estimateAffinePartial2D`) | Points d'intérêt binaires, appariement, rejet des faux appariements, transformation robuste | Méthode d'alignement « orb » (expérience C) |
| **Rotsearch** : seuillage d'Otsu (`threshold`), `moments` (centroïde), recherche d'angle par **NCC** | Masque de l'objet, recentrage, angle qui maximise la corrélation normalisée | Méthode d'alignement « rotsearch » (expérience C) |
| **OpenCV – `findTransformECC`, `warpAffine`, `invertAffineTransform`** | Affinage par maximisation de la corrélation ; application et inversion de la transformation | Affiner l'alignement et l'appliquer aux images et masques |
| **`src.preprocessing`** (`Aligner`, `Preprocessor`, `ncc`, `otsu_mask`) | Implémentation du prétraitement du projet | Exécuter et comparer les variantes |
| **scikit-learn – `roc_auc_score`** | AUROC | Mesurer l'effet du prétraitement sur la détection |
| **`time`** | Chronométrage | Coût en temps de chaque méthode d'alignement |
| **NumPy, pandas, Matplotlib** | Calcul, tableaux, graphiques | Tableaux de résultats (PSNR/SSIM, NCC, temps) et figures |
