# Visual Anomaly Detection (Sujet 16) : le projet de A à Z

**Objectif** : repérer automatiquement les défauts sur des images industrielles (une bouteille, une noisette, un tapis) et montrer où ils se trouvent.
**Contrainte** : on apprend **uniquement sur des images saines**, comme dans une usine où les défauts sont rares et variés.

---

## 1. Les grandes parties du projet

| Partie | Rôle | Où |
|---|---|---|
| Données | Jeu MVTec AD : 3 catégories, images saines et défectueuses, masques des défauts | `data/mvtec/` |
| Configuration | Tous les réglages en un seul fichier | `config.yaml` |
| Cœur du code | 8 modules Python (≈ 1 800 lignes) | `src/` |
| Scripts à lancer | Entraîner, évaluer, prédire, interface | `train.py`, `save_models.py`, `evaluate.py`, `predict.py`, `app.py` |
| Notebooks | La démarche expliquée et justifiée, de 00 à 06 | `notebooks/`, générés par `tools/` |
| Résultats | Tableaux CSV, figures, modèles sauvegardés | `results/`, `models/`, `models_app/` |

Les 8 modules de `src/` :

| Module | Rôle |
|---|---|
| `data_loader.py` | liste, découpe (train/val) et charge les images et les masques |
| `preprocessing.py` | gris 256 × 256, médian, normalisation, alignement, image de référence |
| `features.py` | caractéristiques par zone, ORB/SIFT en sac de mots, cache |
| `synthetic.py` | défauts artificiels : tache, rayure, fissure, cutpaste |
| `models.py` | pipeline ACP + OC-SVM ou Isolation Forest, ensembles, détecteur |
| `training.py` | validation croisée à 5 plis et sélection du meilleur candidat |
| `inference.py` | analyse d'une image : contrôle, score, carte de chaleur, régions |
| `evaluation.py` | métriques image et pixel, ablation |

---

## 2. Les étapes de A à Z

### A. Préparer l'environnement
- Python 3.12 dans un environnement virtuel : `python -m venv .venv`, puis `pip install -r requirements.txt`.
- Télécharger MVTec AD dans `data/mvtec/`.
- OpenCV 4.10.0.84 et scikit-learn 1.5.2 sont figés : Smart App Control de Windows bloque les autres versions.

### B. Explorer les données (notebook 01)

| Catégorie | Train | Val | Test sain | Test défauts |
|---|---|---|---|---|
| bottle | 167 | 42 | 20 | 63 |
| hazelnut | 313 | 78 | 40 | 70 |
| carpet | 224 | 56 | 28 | 89 |

- **880 images saines** servent à apprendre ; les **310 images de test** ne sont jamais utilisées pour faire un choix.
- Ce qu'on a constaté :
  - les défauts sont parfois minuscules (une coupure sur la noisette fait 0,8 % de l'image) ;
  - la noisette tourne et se déplace d'une image à l'autre ;
  - l'éclairage du tapis change dans le test ;
  - un histogramme global ne permet pas de séparer les images saines des défectueuses (AUROC ≈ 0,5). Il faut donc **travailler par zones**.

### C. Choisir le prétraitement (notebook 02, `preprocessing.py`)
1. **Gris + 256 × 256** avec `INTER_AREA`, qui évite le repliement (Ch. 2).
2. **Filtre médian 3 × 3** contre le bruit impulsionnel : il fait passer le PSNR de 17,70 à 34,85 dB (Ch. 3). Il n'est pas utilisé pour le tapis.
3. **Normalisation** :
   - aucune pour la bouteille et la noisette ;
   - **normalisation locale** pour le tapis (on soustrait le fond estimé par un flou gaussien, puis on divise par le contraste local). Sans elle, son AUROC tombe de 0,779 à 0,351.
4. **Alignement** des objets :
   - on recentre sur le centroïde du masque Otsu, on cherche la meilleure rotation par corrélation (NCC), puis on affine avec ECC ;
   - ORB + RANSAC a été testé et rejeté : il ne réussit que 21 % du temps sur la bouteille et 0 % sur la noisette ;
   - on construit une **image de référence** : la médiane des images saines alignées.

### D. Extraire les caractéristiques (notebook 03, `features.py`)
- **Découpage en zones** :
  - 32 px avec un pas de 16, soit 225 zones ;
  - pour la noisette, 16 px avec un pas de 8, soit 961 zones, à cause de ses défauts fins.
- **Mesures par zone** :
  - histogramme de 16 classes ;
  - moyenne, écart-type et contraste ;
  - énergie de **Sobel** ;
  - **résidu |I − I_réf|** (moyenne et max), calculé pour les objets seulement.
- **Descripteurs globaux** : ORB et SIFT regroupés en sac de mots visuels (K-Means, 64 mots). Ils ont été testés mais pas retenus.
- Tout est **mis en cache** dans `models/cache/`, avec un nom qui dépend des réglages de la config.

### E. Fabriquer des défauts synthétiques (`synthetic.py`)
- Comme on n'a pas le droit d'utiliser les vrais défauts pour choisir, on en crée : **tache, rayure, fissure, cutpaste**.
- Chaque défaut couvre 1 à 5 % de l'image et on ajoute un défaut par image saine. Leur masque est connu.

### F. Apprendre et sélectionner (notebook 04, `models.py` et `training.py`)
- **Pipeline de chaque modèle** : VarianceThreshold → StandardScaler → **ACP 95 %** → **One-Class SVM** (RBF, ν = 0,05) ou **Isolation Forest** (100 arbres).
- **48 candidats** comparés : 3 familles de caractéristiques × 2 stratégies (un modèle par position ou un modèle partagé) × 4 modèles (OC-SVM avec γ = scale, 0,02 ou 0,5, et Isolation Forest) × 2 agrégations (max, top 3).
- **Validation croisée à 5 plis** : chaque pli apprend sur 4/5 des images saines et note le 1/5 restant ainsi que ses versions synthétiques.
- **Critère de choix** : l'AUROC sur les défauts synthétiques, calculée hors pli. Le test n'intervient jamais dans le choix.
- **Retenu** : les caractéristiques **sans histogramme** avec un **OC-SVM**, pour les 3 catégories (critère 0,996 / 0,895 / 0,956).
- **Détecteur final** :
  - l'ensemble des **5 modèles de pli**, dont on moyenne les scores ;
  - un z-score par zone ;
  - un **seuil au 95ᵉ centile** des scores sains hors pli, soit 1,922 pour la bouteille, 1,677 pour la noisette et 1,851 pour le tapis.
- **Sauvegarde** : `models/<cat>_detector.joblib`. Le fichier contient aussi le prétraitement ajusté.
- `save_models.py` fait la même chose avec un Isolation Forest à modèle partagé, pour l'interface : `models_app/`.

### G. Inférence sur une image (notebook 05, `inference.py`)
1. Charger l'image brute.
2. Prétraiter et aligner.
3. **Contrôle INVALIDE** : l'image est rejetée si l'écart-type de ses niveaux de gris est < 2, ou, pour un objet, si sa corrélation avec la référence est < 0,5.
4. Calculer les caractéristiques des zones, puis le score de chaque zone (moyenne des 5 modèles, z-score).
5. Score de l'image = la zone la plus suspecte. S'il dépasse le seuil, c'est une **ANOMALIE**, sinon l'image est **NORMALE**.
6. **Carte de chaleur** : lissage gaussien σ = 4, puis remise sur l'image d'origine avec la matrice d'alignement inverse.
7. **Régions** : on garde z > 3, puis on mesure chaque région avec findContours (contours), contourArea (aire), boundingRect (boîte) et moments (centroïde).

### H. Évaluer (notebook 06, `evaluation.py`, `evaluate.py`)

| | AUROC image | AP | F1 | Détectés | Fausses alarmes | AUROC pixel |
|---|---|---|---|---|---|---|
| bottle | **0,990** | 0,997 | 0,961 | 61/63 | 3/20 | 0,954 |
| hazelnut | **0,846** | 0,914 | 0,803 | 51/70 | 6/40 | 0,886 |
| carpet | **0,779** | 0,923 | 0,560 | 35/89 | 1/28 | 0,771 |

- **Ablation** : on retire une brique à la fois pour mesurer ce qu'elle apporte. Par exemple :
  - avec des zones de 32 px, la noisette passe de 0,846 à 0,710 ;
  - sans normalisation locale, le tapis passe de 0,779 à 0,351.
- **Limites documentées** :
  - les défauts synthétiques sont ajoutés après le prétraitement ;
  - les images saines qui servent à construire l'image de référence sont aussi notées par le modèle, ce qui biaise un peu leur score ;
  - certains défauts du tapis sont peu visibles par ces caractéristiques.

### I. Utiliser le projet
- **En ligne de commande** : `python predict.py --category bottle --image <chemin>` affiche NORMALE, ANOMALIE ou INVALIDE, et enregistre une figure dans `results/predictions/`.
- **Interface web** : `streamlit run app.py`, puis http://localhost:8501. On choisit l'OC-SVM ou l'Isolation Forest, on dépose une image, et la page affiche le verdict, la carte de chaleur et les boîtes.

### J. Documenter et livrer
- **Notebooks** : générés par `tools/make_nbXX.py`, exécutés par `tools/run_notebook.py`, avec les conclusions dans `tools/conclusions/`. Le notebook 00 est la synthèse.
- **README** : méthode, justifications et limites.
- **Git et GitHub** : `hiba111111111/visual-anomaly-detection`.
- **Pages HTML** : `presentation.html` (présentation), `resume_cours.html` (cours ↔ projet) et `architecture.html` (architecture et flux animés).

---

## 3. Les modèles utilisés

### One-Class SVM (OC-SVM) : le modèle principal
**Définition** : une variante du SVM qui n'apprend qu'**une seule classe**, les images saines. Il trace une **frontière** qui entoure les points sains dans l'espace des caractéristiques. Un nouveau point est **à l'intérieur** (normal) ou **à l'extérieur** (anomalie), et son score est sa distance à cette frontière.
- **Noyau RBF** : la frontière peut être courbe et épouser la forme du nuage sain. Le paramètre **γ** règle la finesse de la courbure.
- **ν = 0,05** : on accepte qu'environ 5 % des images saines tombent hors de la frontière, pour ne pas se coller au bruit.
- **Image mentale** : un **élastique** tendu autour des points sains.

### Isolation Forest (IForest) : le modèle comparé, proposé dans l'interface
**Définition** : un ensemble d'**arbres de décision aléatoires** (100 ici). Chaque arbre coupe les données au hasard, une caractéristique et un seuil à la fois, jusqu'à **isoler** chaque point. Une anomalie est rare et différente, donc elle est isolée en **peu de coupes**. Moins il faut de coupes en moyenne, plus le point est anormal.
- **Image mentale** : un **jeu de « devine qui ? »** : il faut peu de questions pour trouver l'intrus.

### Les briques autour des modèles
- **ACP (analyse en composantes principales)** : elle projette les caractéristiques sur les directions de plus grande variance et en garde **95 %**. Le modèle reçoit moins de dimensions et moins de bruit (c'est l'idée des Eigenfaces, Ch. 1).
- **StandardScaler** : il met chaque caractéristique à moyenne 0 et écart-type 1, pour qu'aucune ne domine à cause de son unité.
- **VarianceThreshold** : il retire les colonnes constantes, qui feraient diviser par zéro.
- **K-Means** : il regroupe les descripteurs ORB/SIFT en **64 mots visuels** (sac de mots). Il a été testé pour un score global, puis non retenu.
- **Ensemble de 5 plis** : le score final est la moyenne des 5 modèles appris en validation croisée, ce qui donne un score plus stable qu'un seul modèle.

### Différences entre OC-SVM et Isolation Forest

| | One-Class SVM | Isolation Forest |
|---|---|---|
| Idée | entourer les sains par une **frontière** | **isoler** les points par des coupes aléatoires |
| Score | distance à la frontière | nombre moyen de coupes pour isoler le point |
| Type de frontière | lisse et courbe (noyau RBF) | en escalier (coupes parallèles aux axes) |
| Paramètres clés | ν (part de sains acceptée dehors), γ (courbure) | nombre d'arbres, taille des échantillons |
| Sensibilité | aux **petits écarts** proches du nuage sain | aux points **très isolés** ; moins aux écarts fins |
| Mise à l'échelle | indispensable (StandardScaler) | peu sensible |
| Taille du modèle | légère (vecteurs de support) | lourde : un modèle par position = 1,2 à 5 Go, donc modèle partagé seulement |
| Comportement observé | détecte plus, avec plus de fausses alarmes | plus prudent : moins de fausses alarmes, plus de défauts manqués |

**Résultats comparés** (les choix sont faits sur le critère synthétique, jamais sur le test) :

| | Critère synthétique OC-SVM | Critère synthétique IForest | AUROC test OC-SVM | AUROC test IForest |
|---|---|---|---|---|
| bottle | **0,996** | 0,900 | **0,990** | 0,891 |
| hazelnut | **0,895** | 0,852 | 0,846 | 0,905 |
| carpet | **0,956** | 0,942 | 0,779 | 0,824 |

- L'OC-SVM est retenu parce qu'il gagne sur le **critère de sélection** pour les 3 catégories.
- Sur le test, l'IForest fait mieux pour la noisette et le tapis. Mais choisir d'après le test reviendrait à tricher, puisque le test doit rester une mesure indépendante.
- **Exemple, noisette :**
  - l'OC-SVM détecte 51 défauts sur 70, avec 6 fausses alarmes sur 40 ;
  - l'IForest en détecte 37 sur 70, avec 1 fausse alarme sur 40 ;
  - sur `crack/016.png`, l'OC-SVM donne 2,41 > seuil 1,68, donc ANOMALIE, alors que l'IForest donne 1,50 < seuil 1,65, donc NORMALE. La fissure fine s'écarte un peu du nuage sain : l'OC-SVM le voit, l'IForest ne l'isole pas assez vite.

---

## 4. Outils et technologies

| Domaine | Outil | Usage |
|---|---|---|
| Langage | **Python 3.12** + `.venv` | tout le projet |
| Vision | **OpenCV 4.10** | gris, redimensionnement, médian, gaussien, Otsu, moments, warpAffine, ECC, Sobel, ORB, SIFT, contours |
| Apprentissage | **scikit-learn 1.5.2** | ACP, One-Class SVM, Isolation Forest, K-Means, KFold, AUROC, AP, F1 |
| Calcul | **NumPy** | matrices d'images, zones, z-scores |
| Tableaux | **pandas** | sélection, métriques, ablation (CSV) |
| Qualité d'image | **scikit-image** | PSNR et SSIM pour choisir le filtre |
| Figures | **matplotlib** | notebooks et figures de predict.py |
| Interface | **Streamlit** | application web locale |
| Sauvegarde | **joblib** | détecteurs et cache |
| Configuration | **PyYAML** | lecture de config.yaml |
| Notebooks | **Jupyter** (nbformat, nbclient, ipykernel) | génération et exécution automatiques |
| Progression | **tqdm** | barres de progression |
| Versionnage | **Git + GitHub** | dépôt du projet |
| Éditeur | **VS Code** | développement |
| Données | **MVTec AD** | bottle, hazelnut, carpet (PNG, licence CC BY-NC-SA 4.0) |

---

## 5. Commandes principales

```
.venv\Scripts\activate
pip install -r requirements.txt

python train.py --all                 # entraîner les OC-SVM
python save_models.py                 # entraîner les Isolation Forest de l'interface
python evaluate.py --all              # mesurer sur le test
python evaluate.py --all --ablation   # étude d'ablation
python predict.py --category bottle --image data\mvtec\bottle\test\broken_large
streamlit run app.py                  # interface : http://localhost:8501
```

---

## 6. Le lien avec le cours, en une phrase
Le projet est une **chaîne de vision complète** (Ch. 1) : la formation de l'image et le prétraitement (Ch. 2 : interpolation, normalisation, Otsu, géométrie, soustraction), le filtrage (Ch. 3 : médian, gaussien, Sobel, contours), puis l'apprentissage (Ch. 1 : ACP et SVM).
