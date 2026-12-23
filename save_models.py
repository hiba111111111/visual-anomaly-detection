"""Entraîne et sauvegarde les détecteurs ISOLATION FOREST utilisés par l'interface (app.py).

    python save_models.py            # toutes les catégories de config.yaml
    python save_models.py --category bottle

Les détecteurs One-Class SVM du projet existent déjà (models/<catégorie>_detector.joblib) :
ils ne sont ni réentraînés ni modifiés. Ce script ne crée que models_app/<catégorie>_iforest_detector.joblib.

Même protocole que src/training.py (run_selection) :
  - mêmes caractéristiques (cache models/cache, prétraitement et extracteur ajustés du projet) ;
  - images SAINES uniquement (train + val), validation croisée à 5 plis ;
  - détecteur = ensemble des 5 modèles de pli (VarianceThreshold -> StandardScaler -> ACP -> IForest) ;
  - calibration des zones (z-score) sur les scores hors-pli des images saines ;
  - seuil = 95e centile des scores hors-pli des images saines.
Choix de la configuration : meilleur « AUROC synthétique (sélection) » parmi les Isolation Forest
à MODÈLE PARTAGÉ du tableau de sélection du projet (results/04_apprentissage/selection_zones_*.csv).
La stratégie « un modèle par position » n'est pas retenue : 225 à 961 forêts x 5 plis = 1,2 à 5 Go.
L'AUROC de test n'est jamais utilisée pour choisir (affichée seulement pour information).
"""
import argparse
import ast
import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_loader import PROJECT_ROOT, load_config
from src.features import compute_features
from src.models import AnomalyDetector, ZoneEnsemble, aggregate
from src.training import feature_sets, make_folds, make_zone_model

OUT_DIR = PROJECT_ROOT / "models_app"


def choose_config(category: str, cfg: dict) -> pd.Series:
    """Meilleure configuration Isolation Forest « shared » selon le critère synthétique du projet."""
    df = pd.read_csv(PROJECT_ROOT / cfg["paths"]["results"] / "04_apprentissage" / f"selection_zones_{category}.csv")
    # Seuls les Isolation Forest à modèle partagé, classés par AUROC synthétique puis par temps.
    df = df[(df["modèle"] == "iforest") & (df["stratégie"] == "shared")]
    return df.sort_values(["AUROC synthétique (sélection)", "temps (s)"], ascending=[False, True]).iloc[0]


def train_iforest(category: str, cfg: dict) -> Path:
    row = choose_config(category, cfg)
    # Caractéristiques déjà calculées (cache) : mêmes que pour le One-Class SVM.
    feats = compute_features(category, cfg, verbose=True)
    fx = feats["fx"]
    cand = {"features": row["caractéristiques"], "cols": feature_sets(cfg, fx)[row["caractéristiques"]],
            "strategy": "shared", "kind": "iforest", "params": ast.literal_eval(row["paramètres"])}
    k_top = cfg["inference"]["topk_zones"]
    how = "max" if row["agrégation"] == "max" else "topk"
    print(f"[{category}] configuration : {cand['features']} | shared | iforest{cand['params']} | "
          f"agrégation {row['agrégation']} (critère synthétique {row['AUROC synthétique (sélection)']:.3f})")

    # images saines = train + val (même ordre que src/training.healthy_and_synthetic)
    H = np.concatenate([feats["train"]["zones"], feats["val"]["zones"]])
    folds = make_folds(len(H), cfg)

    # validation croisée : scores hors-pli des images saines (même logique que training.cross_val_scores)
    oof = np.zeros(H.shape[:2])
    members = []
    for k, (tr, va) in enumerate(folds, 1):
        m = make_zone_model(cand, cfg).fit(H[tr])
        oof[va] = m.raw(H[va])
        members.append(m)
        print(f"[{category}] pli {k}/{len(folds)} entraîné")

    # Ensemble des 5 modèles de pli + moyenne / écart-type des scores hors-pli (z-score des zones).
    zone_ens = ZoneEnsemble(members, "shared").calibrate_from_oof(oof)
    # Score d'image des images saines (max ou top-k des zones), puis normalisation.
    comp_h = aggregate((oof - zone_ens.mu_) / zone_ens.sd_, how, k_top)
    mu, sd = float(comp_h.mean()), float(comp_h.std() + 1e-6)
    healthy_scores = (comp_h - mu) / sd

    # Même objet détecteur que le projet : Inspector et l'interface l'utilisent sans changement.
    det = AnomalyDetector(zone_model=zone_ens, global_model=None, agg=how, topk=k_top,
                          threshold_percentile=cfg["model"]["threshold_percentile"], category=category,
                          pre=feats["pre"], fx=fx)
    det.comp_mu_, det.comp_sd_ = {"zones": mu}, {"zones": sd}
    det.threshold_ = float(np.percentile(healthy_scores, det.threshold_percentile))

    # information seulement (pas de choix) : AUROC sur le test
    te = feats["test"]
    test_scores = det.score_features(te["zones"], np.zeros((len(te["zones"]), 1)))[0]
    auc = float(roc_auc_score(te["labels"], test_scores))
    det.info = {"zone": f"{cand['features']} | shared | iforest({cand['params']})",
                "agrégation": row["agrégation"], "global": None,
                "AUROC synthétique": float(row["AUROC synthétique (sélection)"]), "AUROC test": auc,
                "images saines (calibration)": int(len(H)), "plis": len(folds),
                "seuil": f"{det.threshold_percentile:g}e centile des scores hors-pli des images saines"}

    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{category}_iforest_detector.joblib"
    joblib.dump(det, path, compress=3)    # modèle (5 plis, avec StandardScaler + ACP) + calibration + seuil
    print(f"[{category}] seuil {det.threshold_:.3f} | AUROC test (info) {auc:.3f} | sauvegardé : {path}")
    # Libère la mémoire avant la catégorie suivante.
    del feats, H, det
    gc.collect()
    return path


def main():
    ap = argparse.ArgumentParser(description="Sauvegarde des détecteurs Isolation Forest pour l'interface")
    ap.add_argument("--category", help="catégorie (défaut : toutes celles de config.yaml)")
    a = ap.parse_args()
    cfg = load_config()
    for c in ([a.category] if a.category else cfg["data"]["categories"]):
        train_iforest(c, cfg)


if __name__ == "__main__":
    main()
