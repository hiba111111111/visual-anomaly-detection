# Sujet 16 — Visual Anomaly Detection (Image)

Détection d'anomalies visuelles **semi-supervisée** sur le jeu **MVTec AD** (catégories `bottle`, `hazelnut`, `carpet`) :
les modèles n'apprennent que sur des images **saines**, puis signalent tout écart majeur à la distribution normale comme anomalie,
et le localisent.

📄 **Rapport technique complet (5 pages) : [Rapport_technique.pdf](Rapport_technique.pdf)**

Cours de Vision par Ordinateur (S9). Pipeline imposé par le cahier des charges :

| Phase | Réalisation | Cours |
|---|---|---|
| 1. Prétraitement | niveaux de gris, 256×256 (`INTER_AREA`) ; **filtre médian 3×3** ; normalisation **locale** de l'éclairage (texture) ; **alignement spatial** (centroïde de la région Otsu, puis recherche de rotation par corrélation) | Ch. 2, Ch. 3 |
| 2. Caractéristiques | **histogrammes d'intensité par zone** (zones de 32 ou 16 px qui se chevauchent), moyenne, écart-type, contraste, Sobel, **résidu \|I − I_ref\|** ; **ORB / SIFT** en sac de mots visuels | Ch. 1, 2, 3 |
| 3. Apprentissage | **One-Class SVM** et **Isolation Forest** (scikit-learn) sur les seules images saines ; ACP ; validation croisée en 5 plis ; choix des réglages par **anomalies synthétiques** (aucun vrai défaut utilisé) | Ch. 1 |
| 4. Reconnaissance | score > seuil → **ANOMALIE** ; carte de chaleur ; contours, boîte englobante, aire, centroïde du défaut | Ch. 3 |

---

## Résultats (test MVTec AD)

Aucun vrai défaut n'est utilisé pour entraîner, choisir les réglages ou fixer le seuil
(seuil = 95e centile des scores hors-pli des images saines → 5 % de fausses alarmes visées).

| Catégorie | AUROC image | AP | F1 | Défauts détectés | Sains rejetés à tort | AUROC pixel |
|---|---|---|---|---|---|---|
| bottle | **0,990** | 0,997 | **0,961** | 61/63 | 3/20 | **0,954** |
| hazelnut | 0,846 | 0,914 | 0,803 | 51/70 | 6/40 | 0,886 |
| carpet | 0,779 | 0,923 | 0,560 | 35/89 | 1/28 | 0,771 |

Les défauts grands ou contrastés sont très bien détectés (AUROC de 0,92 à 1,00) ; ceux qui couvrent moins de 1 % de l'image
le sont mal (de 0,67 à 0,72). L'analyse complète, l'étude d'ablation et les limites se trouvent dans `notebooks/06_evaluation.ipynb`.

Configuration finale retenue (`config.yaml`) :

| | Débruitage | Normalisation | Alignement | Zones | Modèle |
|---|---|---|---|---|---|
| bottle | médian 3×3 | aucune | rotsearch | 32 px | OC-SVM par position |
| hazelnut | médian 3×3 | aucune | rotsearch | 16 px | OC-SVM par position |
| carpet | aucun | locale (`localnorm`) | aucun (texture) | 32 px | OC-SVM partagé |

---

## Installation (Windows)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> ⚠️ **Smart App Control (Windows 11)** bloque les DLL des versions très récentes de certaines bibliothèques
> (`ImportError: DLL load failed … Une stratégie de contrôle d'application a bloqué ce fichier`).
> Les versions figées dans `requirements.txt` (**opencv-python 4.10.0.84**, **scikit-learn 1.5.2**) fonctionnent :
> **ne pas les mettre à jour** sans vérifier l'import.

Données : télécharger MVTec AD (Kaggle ou site officiel de MVTec) et placer chaque catégorie dans `data/mvtec/<catégorie>/`
(`train/good`, `test/<type>`, `ground_truth/<type>`). Licence CC BY-NC-SA 4.0 : citer
*Bergmann et al., « MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019*.

---

## Utilisation

```
# Entraînement (images saines uniquement) -> models/<catégorie>_detector.joblib
.venv\Scripts\python.exe train.py --category bottle
.venv\Scripts\python.exe train.py --all

# Inférence sur des images brutes -> décision + image annotée dans results/predictions/
.venv\Scripts\python.exe predict.py --category bottle --image data\mvtec\bottle\test\broken_large\000.png
.venv\Scripts\python.exe predict.py --category carpet --image chemin\vers\un\dossier

# Évaluation (métriques) et étude d'ablation (longue : réentraîne des variantes)
.venv\Scripts\python.exe evaluate.py --all
.venv\Scripts\python.exe evaluate.py --all --ablation
```

Exemple de sortie de `predict.py` :

```
000.png   ANOMALIE  score   7.14 (seuil 2.04)   305 ms
    région 1: boîte x=279 y=281 560x619 px | aire 23.85 % | centroïde (576, 631) | z max 17.9
```

**Images invalides.** Avant toute décision, `predict.py` et `app.py` vérifient que l'image est exploitable. Sinon, ils affichent
`INVALIDE` et la raison, sans rendre de décision :
- l'image est presque uniforme (écart-type des niveaux de gris < 2 ; les images MVTec sont toutes à 7,4 ou plus) ;
- pour bottle et hazelnut, l'objet n'est pas reconnu : corrélation avec l'image de référence < 0,5 après alignement
  (les images MVTec sont toutes à 0,61 ou plus). Une noisette envoyée au détecteur de bouteilles est ainsi rejetée.

Pour carpet, il n'y a pas d'alignement, donc seul le premier test s'applique. Aucune des 310 images de test n'est rejetée,
et les métriques sont inchangées.

Durées indicatives (CPU) : environ 0,1 à 1,4 s par image en inférence ; de 5 à 40 minutes d'entraînement par catégorie
(hazelnut est la plus longue : 961 zones). Les caractéristiques sont mises en cache dans `models/cache/`.

---

## Organisation

```
config.yaml                 tous les paramètres (prétraitement, caractéristiques, grille de modèles, seuil)
train.py / predict.py / evaluate.py
src/
  data_loader.py            lecture de MVTec AD, découpage apprentissage / validation
  preprocessing.py          gris, débruitage, normalisation, alignement, image de référence
  features.py               caractéristiques par zone + ORB/SIFT (sac de mots), cache disque
  synthetic.py              anomalies synthétiques (tache, rayure, fissure, copier-coller)
  models.py                 OC-SVM / Isolation Forest, modèles par zone, ensembles, détecteur
  training.py               validation croisée, sélection sans vrai défaut, seuil
  inference.py              décision, carte de chaleur, régions (boîte, aire, centroïde)
  evaluation.py             métriques image / défaut / pixel, étude d'ablation
notebooks/
  00_synthese.ipynb         vue d'ensemble pour la soutenance
  01_exploration … 06_evaluation   une étape du projet par notebook (exécutés, avec conclusions)
tools/                      génération et exécution des notebooks (voir tools/README.md)
models/                     détecteurs entraînés (*.joblib) et cache des caractéristiques
results/                    figures et tableaux de chaque notebook, prédictions
```

---

## Démarche et choix (résumé)

1. **Exploration** (01) : un histogramme global ne suffit pas (AUROC ≈ 0,5) ; l'éclairage diffère entre images
   d'apprentissage et de test ; la moitié des défauts couvrent moins de 1/64 de l'image → zones petites et qui se chevauchent.
2. **Prétraitement** (02) : le médian 3×3 est le meilleur filtre contre le bruit impulsionnel (PSNR 34,8 dB, SSIM 0,91).
   ORB + RANSAC **n'aligne pas deux objets différents** (0 à 21 % de réussite) → alignement par centroïde et rotation.
   Pour la texture, la normalisation **locale** corrige un éclairage non uniforme du test.
3. **Caractéristiques** (03) : le résidu et les statistiques par zone sont les plus discriminants pour les objets,
   l'histogramme par zone pour la texture ; ORB/SIFT en global sont nettement moins bons.
4. **Apprentissage** (04) : sélection par **anomalies synthétiques** notées hors-pli. Deux problèmes de la première
   version (défauts simulés trop petits ; seuil calibré sur trop peu d'images) ont été corrigés.
5. **Inférence** (05) : la chaîne sur images brutes reproduit exactement l'apprentissage ; la région la plus anormale
   tombe sur le vrai défaut dans 80 à 100 % des cas.
6. **Évaluation** (06) : métriques image, défaut et pixel ; ablation ; choix final du prétraitement par le critère sans étiquettes.

### Pourquoi les détecteurs finaux n'utilisent ni l'histogramme par zone ni ORB/SIFT

Le sujet cite les histogrammes d'intensité par zone et les descripteurs ORB/SIFT. Les deux sont **implémentés,
calculés et mis en concurrence** dans la sélection (notebooks 03, 04 et 06). Le choix final est fait par la règle
annoncée à l'avance : le meilleur critère **synthétique hors-pli**, sans aucun vrai défaut. C'est cette règle qui les écarte.

1. **Histogramme par zone.** On compare les jeux de caractéristiques « toutes » (avec histogramme) et « sans_histogramme ».
   Le critère de sélection est toujours meilleur sans l'histogramme. Le test, consulté seulement après coup, confirme ce choix :

   | AUROC (meilleure config.) | bottle | hazelnut | carpet |
   |---|---|---|---|
   | critère synthétique : avec histogramme | 0,992 | 0,861 | 0,932 |
   | critère synthétique : sans histogramme | **0,996** | **0,895** | **0,956** |
   | test (rapport) : avec histogramme | 0,967 | 0,901 | 0,813 |
   | test (rapport) : sans histogramme | **0,990** | **0,914** | **0,834** |

   Ses 16 classes se recoupent avec les statistiques d'intensité (moyenne, écart-type, contraste), qui en sont des résumés,
   et ajoutent du bruit sur des zones de 16 ou 32 px. Seule, la famille « histogramme » donne dans l'ablation une AUROC de test de
   0,933 (bottle) et 0,446 (hazelnut), contre 0,987 et 0,869 pour les statistiques seules.
   Exception honnête : sur **carpet**, l'histogramme seul a une AUROC de test un peu plus haute que le modèle retenu
   (0,792 contre 0,779), mais son seuil ne détecte aucun défaut (F1 = 0). Le critère synthétique l'a écarté (0,775 contre 0,956).
   Le retenir à cause du test reviendrait à choisir sur le test.

2. **ORB / SIFT** (sac de mots visuels, erreur de quantification, appariement avec la référence). Ces descripteurs ne sont
   ajoutés au score que s'ils améliorent le critère d'au moins 0,005. Ce n'est le cas pour aucune catégorie :

   | critère synthétique (test pour info) | bottle | hazelnut | carpet |
   |---|---|---|---|
   | zones seules | 0,996 (0,990) | **0,895** (0,846) | **0,956** (0,779) |
   | zones + ORB/SIFT | 0,996 (0,979) | 0,873 (0,827) | 0,930 (0,675) |
   | ORB/SIFT seuls, test | 0,910 | 0,656 | 0,449 |

   Ce sont des descripteurs **globaux** : un défaut de 1 % de l'image ne change que quelques points clés sur 500.
   Ils sont aussi conçus pour être **invariants** à l'éclairage et aux petites déformations, exactement ce qui trahit un défaut.
   Pour l'alignement, ORB + RANSAC a aussi été testé et écarté (notebook 02 : 0 à 21 % de réussite entre deux objets différents).
   ORB reste affiché dans l'interface `app.py` à titre illustratif.

En résumé, histogrammes et ORB/SIFT font partie de la démarche comme **méthodes candidates évaluées**. Leur absence du modèle
final est un **résultat** de la sélection sans vrai défaut, pas un oubli.

**Limites** : critère de sélection peu fiable pour hazelnut et carpet ; 15 % de fausses alarmes sur bottle et hazelnut
(mesurés sur 20 et 40 images seulement) ; localisation grossière (résolution des zones) ; approche classique limitée
sur les défauts de moins de 1 % de l'image et sur les produits naturels de forme variable.

Deux biais de méthode connus, non corrigés (leur correction demanderait de tout réentraîner) :
- **Défauts synthétiques ajoutés après le prétraitement.** Le critère de sélection ne voit pas comment le filtre ou la
  normalisation transforment un défaut. Il compare donc les variantes de prétraitement de façon imparfaite. Correction possible :
  dégrader l'image brute, puis lui appliquer la chaîne de prétraitement.
- **Légère fuite dans la validation croisée.** L'image de référence (médiane des images saines, utilisée pour l'alignement et
  pour le résidu |I − I_ref|) est construite sur `train` avant le découpage en 5 plis. Une image saine notée « hors-pli » a donc
  contribué à la référence. L'effet est faible (résidu moyen 0,0183 sur `train` contre 0,0186 sur `val` pour bottle ;
  0,0241 contre 0,0265 pour hazelnut). Il rend le seuil un peu trop bas, ce qui ajoute quelques fausses alarmes. Le décalage
  entre les images d'apprentissage et de test pèse davantage (0,0203 et 0,0296 sur les images saines du test).
