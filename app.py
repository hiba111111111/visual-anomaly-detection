"""Interface de démonstration : détection d'anomalies visuelles (MVTec AD).

    streamlit run app.py

Réutilise directement le code du projet (aucune copie, aucune modification) :
  - src.inference.Inspector.predict : prétraitement (gris 256, filtre médian, normalisation,
    alignement), caractéristiques par zones, scores, seuil, carte de chaleur, régions ;
  - src.features : détecteur ORB et histogrammes de zones.
Modèles : One-Class SVM = models/<catégorie>_detector.joblib (projet)
          Isolation Forest = models_app/<catégorie>_iforest_detector.joblib (créé par save_models.py)
"""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.data_loader import IMG_EXT, PROJECT_ROOT, load_config, load_image
from src.features import make_detector, zone_grid
from src.inference import Inspector

MODELS = {
    "One-Class SVM": lambda cat: PROJECT_ROOT / "models" / f"{cat}_detector.joblib",
    "Isolation Forest": lambda cat: PROJECT_ROOT / "models_app" / f"{cat}_iforest_detector.joblib",
}

st.set_page_config(page_title="Détection d'anomalies visuelles", page_icon="🔍", layout="wide")


@st.cache_resource
def get_config():
    return load_config()


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_inspector(path: str):
    return Inspector(path, get_config())


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


# --------------------------------------------------------------------------- #
# Barre latérale : paramètres
# --------------------------------------------------------------------------- #
cfg = get_config()
st.sidebar.title("Paramètres")
category = st.sidebar.selectbox("Catégorie", cfg["data"]["categories"])
model_name = st.sidebar.radio("Modèle", list(MODELS))
model_path = MODELS[model_name](category)

st.sidebar.markdown("---")
st.sidebar.subheader("Image")
uploaded = st.sidebar.file_uploader("Importer une image", type=[e.strip(".") for e in IMG_EXT])

example = None
test_dir = PROJECT_ROOT / cfg["data"]["root"] / category / "test"
if test_dir.is_dir():
    examples = sorted(p for p in test_dir.glob("*/*") if p.suffix.lower() in IMG_EXT)
    if examples:
        choice = st.sidebar.selectbox("…ou choisir une image de test MVTec",
                                      ["(aucune)"] + [f"{p.parent.name}/{p.name}" for p in examples])
        if choice != "(aucune)":
            example = test_dir / choice

# --------------------------------------------------------------------------- #
# En-tête
# --------------------------------------------------------------------------- #
st.title("🔍 Détection d'anomalies visuelles")
st.caption("MVTec AD · apprentissage sur images saines uniquement · "
           "prétraitement → caractéristiques par zones → One-Class SVM / Isolation Forest → décision")

if not model_path.exists():
    st.error(f"Modèle introuvable : `{model_path.relative_to(PROJECT_ROOT)}`.  \n"
             + ("Lancez d'abord `python save_models.py`." if model_name == "Isolation Forest"
                else "Lancez d'abord `python train.py --all`."))
    st.stop()

if uploaded is not None:
    raw = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    name = uploaded.name
elif example is not None:
    raw = load_image(example)
    name = f"{example.parent.name}/{example.name}"
else:
    st.info("⬅️ Importez une image (ou choisissez une image de test) dans le panneau de gauche.")
    st.stop()

if raw is None:
    st.error("Impossible de lire cette image.")
    st.stop()

insp = get_inspector(str(model_path))
det = insp.det
with st.spinner("Analyse en cours…"):
    pred = insp.predict(raw)

if not pred.valid:
    st.markdown(
        "<div style='background:#e07b00;color:white;border-radius:12px;padding:18px;text-align:center;"
        "font-size:46px;font-weight:800;letter-spacing:2px'>⚠️ IMAGE INVALIDE</div>",
        unsafe_allow_html=True)
    st.warning(f"Aucune décision n'est rendue : {pred.invalid_reason}.  \n"
               f"Vérifiez que l'image correspond bien à la catégorie **{category}**.")
    a, b = st.columns(2)
    a.image(rgb(pred.original), caption="image importée", use_container_width=True)
    b.image(pred.aligned, caption="après prétraitement", use_container_width=True, clamp=True)
    st.stop()

# --------------------------------------------------------------------------- #
# 1. Décision
# --------------------------------------------------------------------------- #
color = "#d62828" if pred.is_anomaly else "#2a9d55"
icon = "❌" if pred.is_anomaly else "✅"
st.markdown(
    f"<div style='background:{color};color:white;border-radius:12px;padding:18px;text-align:center;"
    f"font-size:46px;font-weight:800;letter-spacing:2px'>{icon} {pred.label}</div>",
    unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Score d'anomalie", f"{pred.score:.2f}")
c2.metric("Seuil", f"{pred.threshold:.2f}")
c3.metric("Écart au seuil", f"{pred.score - pred.threshold:+.2f}")
c4.metric("Temps d'analyse", f"{pred.time_ms:.0f} ms")

fig, ax = plt.subplots(figsize=(10, 1.1))
lim = max(pred.score, pred.threshold) * 1.25 + 0.5
ax.barh([0], [pred.score], color=color, height=0.5)
ax.axvline(pred.threshold, color="black", ls="--", lw=2)
ax.text(pred.threshold, 0.42, f" seuil {pred.threshold:.2f}", va="bottom", fontsize=9)
ax.set_xlim(min(0, pred.score) - 0.5, lim)
ax.set_yticks([])
ax.set_xlabel("score d'anomalie (au-delà du seuil → ANOMALIE)")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
st.pyplot(fig, clear_figure=True)
st.caption(f"Image : **{name}** · catégorie **{category}** · modèle **{model_name}** "
           f"({det.info.get('zone', '')}, agrégation {det.info.get('agrégation', '')}) · "
           f"seuil = {det.info.get('seuil', '')}")

# --------------------------------------------------------------------------- #
# 2. Image originale / image prétraitée
# --------------------------------------------------------------------------- #
st.subheader("Image originale et image prétraitée")
a, b = st.columns(2)
a.image(rgb(pred.original), caption=f"originale ({pred.original.shape[1]}×{pred.original.shape[0]})",
        use_container_width=True)
pre = det.pre
b.image(pred.aligned, caption=(f"prétraitée : gris {pre.size}×{pre.size}, débruitage « {pre.denoise_method} », "
                               f"normalisation « {pre.normalize} », alignement « {pred.align_info.method} » "
                               f"({pred.align_info.angle:.0f}°)"), use_container_width=True, clamp=True)

# --------------------------------------------------------------------------- #
# 3. Caractéristiques : points ORB / histogrammes des zones
# --------------------------------------------------------------------------- #
st.subheader("Caractéristiques")
tab_zone, tab_orb = st.tabs(["Histogrammes des zones", "Points ORB"])
fx = det.fx
grid = zone_grid(pred.aligned.shape[0], fx.zone, fx.stride)
zs = pred.zone_scores.ravel()
top = int(np.argmax(zs))

with tab_zone:
    k = st.slider("Zone à examiner (n° de zone, la plus suspecte par défaut)", 0, len(grid) - 1, top)
    y, x = grid[k]
    view = cv2.cvtColor(pred.aligned, cv2.COLOR_GRAY2RGB)
    for (yy, xx), s in zip(grid, zs):
        if s > insp.z_threshold:
            cv2.rectangle(view, (int(xx), int(yy)), (int(xx) + fx.zone - 1, int(yy) + fx.zone - 1), (255, 140, 0), 1)
    cv2.rectangle(view, (int(x), int(y)), (int(x) + fx.zone - 1, int(y) + fx.zone - 1), (255, 0, 0), 2)
    l, r = st.columns([1, 1.4])
    l.image(view, caption=(f"{len(grid)} zones {fx.zone}×{fx.zone} px (pas {fx.stride}) · "
                           f"rouge : zone n° {k} · orange : zones de z-score > {insp.z_threshold:g}"),
            use_container_width=True)
    nb = fx.hist_bins
    patch = pred.aligned[y:y + fx.zone, x:x + fx.zone]
    h_img = np.bincount((patch.astype(np.int32).ravel() * nb) >> 8, minlength=nb) / patch.size
    fig, ax = plt.subplots(figsize=(6, 3.4))
    centers = np.arange(nb) * (256 / nb) + 128 / nb
    ax.bar(centers, h_img, width=256 / nb * 0.8, color=color, alpha=0.85, label="image analysée")
    if fx.reference is not None and fx.use_residual:
        ref = fx.reference[y:y + fx.zone, x:x + fx.zone]
        h_ref = np.bincount((ref.astype(np.int32).ravel() * nb) >> 8, minlength=nb) / ref.size
        ax.step(centers, h_ref, where="mid", color="black", lw=1.5, label="image de référence (saine)")
    ax.set_xlabel("niveau de gris")
    ax.set_ylabel("fréquence")
    ax.set_title(f"Histogramme ({nb} classes) de la zone n° {k} — z-score {zs[k]:.1f}")
    ax.legend(fontsize=8)
    r.pyplot(fig, clear_figure=True)
    r.caption("Le modèle compare chaque zone aux mêmes zones des images saines (histogramme, moyenne, "
              "écart-type, contraste, gradient de Sobel" + (", écart à la référence" if fx.use_residual else "")
              + ") ; un z-score élevé = zone inhabituelle.")

with tab_orb:
    orb = make_detector("orb", fx.nfeatures)
    kp = orb.detect(pred.aligned, None)
    drawn = cv2.drawKeypoints(cv2.cvtColor(pred.aligned, cv2.COLOR_GRAY2BGR), kp, None, (0, 255, 0),
                              cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    l, r = st.columns([1, 1])
    l.image(rgb(drawn), caption=f"{len(kp)} points ORB détectés (max {fx.nfeatures})", use_container_width=True)
    r.markdown(
        "- ORB = détecteur FAST + descripteur binaire BRIEF orienté (256 bits).\n"
        "- Réglages du projet : `fastThreshold=7` (images peu contrastées), patch 15 px.\n"
        "- Les cercles indiquent l'échelle et l'orientation de chaque point.\n"
        + ("- Le détecteur retenu pour cette catégorie utilise **les caractéristiques de zones** "
           "(le critère de sélection n'a pas retenu le score global ORB/SIFT) : "
           "ces points sont affichés à titre illustratif."
           if det.global_model is None else "- Les descripteurs ORB/SIFT alimentent le score global."))

# --------------------------------------------------------------------------- #
# 4. Carte des zones suspectes
# --------------------------------------------------------------------------- #
st.subheader("Carte des zones suspectes")
vmax = 8.0
l, r = st.columns(2)
fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(rgb(pred.original))
im = ax.imshow(np.clip(pred.heatmap, 0, vmax), cmap="jet", alpha=0.45, vmin=0, vmax=vmax)
ax.axis("off")
ax.set_title("carte de chaleur (z-score des zones)")
fig.colorbar(im, ax=ax, fraction=0.046)
l.pyplot(fig, clear_figure=True)

boxed = rgb(pred.original).copy()
thick = max(2, boxed.shape[0] // 250)
for i, reg in enumerate(pred.regions, 1):
    x, y, w, h = reg.bbox
    cv2.rectangle(boxed, (x, y), (x + w, y + h), (255, 0, 0), thick)
    cv2.putText(boxed, str(i), (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, boxed.shape[0] / 700, (255, 0, 0), thick)
r.image(boxed, caption="régions signalées (boîtes englobantes)", use_container_width=True)

if pred.regions:
    st.table([{"région": i, "boîte (x, y, l, h)": str(reg.bbox), "surface (%)": round(reg.area_pct, 2),
               "centre": f"({reg.centroid[0]:.0f}, {reg.centroid[1]:.0f})", "z-score max": round(reg.peak, 1)}
              for i, reg in enumerate(pred.regions, 1)])
elif pred.is_anomaly:
    st.write("Anomalie détectée, mais aucune région ne dépasse le seuil de localisation.")
else:
    st.write("Image jugée normale : aucune région signalée.")
