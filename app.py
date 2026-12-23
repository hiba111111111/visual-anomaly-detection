"""Interface de démonstration : détection d'anomalies visuelles (MVTec AD).

    streamlit run app.py

Réutilise directement le code du projet (aucune copie, aucune modification) :
  - src.inference.Inspector.predict : prétraitement (gris 256, filtre médian, normalisation,
    alignement), caractéristiques par zones, scores, seuil, carte de chaleur, régions ;
  - src.features : détecteur ORB et histogrammes de zones.
Modèles : One-Class SVM = models/<catégorie>_detector.joblib (projet)
          Isolation Forest = models_app/<catégorie>_iforest_detector.joblib (créé par save_models.py)
Performances affichées : tableaux de results/06_evaluation/ (écrits par evaluate.py).
Thème sombre : .streamlit/config.toml ; le reste du style est dans la constante CSS ci-dessous.
"""
from html import escape
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import IMG_EXT, PROJECT_ROOT, load_config, load_image
from src.features import make_detector, zone_grid
from src.inference import Inspector

MODELS = {
    "One-Class SVM": lambda cat: PROJECT_ROOT / "models" / f"{cat}_detector.joblib",
    "Isolation Forest": lambda cat: PROJECT_ROOT / "models_app" / f"{cat}_iforest_detector.joblib",
}
EVAL_DIR = PROJECT_ROOT / "results" / "06_evaluation"
TEAM = ["Hiba Berni", "Omar Zouhairi", "Zineb Azoulay"]
CAT_LABEL = {"bottle": "Bouteille", "hazelnut": "Noisette", "carpet": "Tapis"}

# Couleurs de l'interface (reprises dans le CSS et dans les figures Matplotlib).
C_BG, C_PANEL, C_LINE = "#0b1220", "#111a2e", "#22304d"
C_TEXT, C_MUTED, C_ACCENT = "#e2e8f0", "#8b9bb8", "#22d3ee"
C_BAD, C_OK, C_WARN = "#f43f5e", "#10b981", "#f59e0b"

st.set_page_config(page_title="Inspection visuelle · détection d'anomalies", page_icon="🔍", layout="wide")

# --------------------------------------------------------------------------- #
# Style : polices, cartes, bandeau de décision, jauge, tableaux
# --------------------------------------------------------------------------- #
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, label {{font-family:'Inter',system-ui,sans-serif;}}
.block-container {{padding-top:1.6rem;padding-bottom:3rem;max-width:1400px;}}
[data-testid="stSidebar"] {{background:#0d1526;border-right:1px solid {C_LINE};}}
[data-testid="stHeader"] {{background:transparent;}}
h1,h2,h3 {{letter-spacing:-.01em;}}
.mono {{font-family:'JetBrains Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums;}}
/* barre de titre */
.topbar {{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;
  border:1px solid {C_LINE};border-radius:14px;padding:16px 20px;margin-bottom:18px;
  background:linear-gradient(135deg,#0f1b33 0%,#0b1220 60%);}}
.brand {{display:flex;gap:14px;align-items:center;}}
.logo {{width:42px;height:42px;border-radius:10px;display:grid;place-items:center;font-size:22px;
  background:rgba(34,211,238,.12);border:1px solid rgba(34,211,238,.45);}}
.brand h1 {{font-size:21px;margin:0;padding:0;font-weight:800;color:{C_TEXT};}}
.brand p {{margin:2px 0 0;font-size:13px;color:{C_MUTED};}}
.chips {{display:flex;flex-wrap:wrap;gap:8px;}}
.chip {{font-size:12.5px;font-weight:600;color:{C_TEXT};border:1px solid {C_LINE};background:{C_PANEL};
  border-radius:999px;padding:5px 12px;}}
.chip b {{color:{C_ACCENT};font-weight:700;}}
.dot {{display:inline-block;width:8px;height:8px;border-radius:50%;background:{C_OK};margin-right:6px;
  box-shadow:0 0 8px {C_OK};}}
/* cartes */
.card {{border:1px solid {C_LINE};border-radius:14px;background:{C_PANEL};padding:16px 18px;height:100%;}}
.card h4 {{margin:0 0 8px;font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:{C_MUTED};font-weight:700;}}
.kpis {{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0 6px;}}
.kpi {{border:1px solid {C_LINE};border-radius:12px;background:{C_PANEL};padding:12px 14px;}}
.kpi span {{display:block;font-size:12px;color:{C_MUTED};font-weight:600;letter-spacing:.04em;text-transform:uppercase;}}
.kpi b {{display:block;font-size:26px;font-weight:700;margin-top:4px;color:{C_TEXT};}}
.kpi small {{color:{C_MUTED};font-size:12px;}}
/* bandeau de décision */
.verdict {{border-radius:16px;padding:20px 24px;display:flex;gap:20px;align-items:center;flex-wrap:wrap;
  border:1px solid var(--v);background:linear-gradient(90deg,color-mix(in srgb,var(--v) 22%,{C_PANEL}) 0%,{C_PANEL} 75%);
  box-shadow:0 0 0 1px color-mix(in srgb,var(--v) 25%,transparent),0 10px 40px -18px var(--v);}}
.verdict .big {{font-size:40px;font-weight:800;letter-spacing:.06em;color:var(--v);line-height:1;}}
.verdict .sub {{color:{C_TEXT};font-size:14.5px;margin-top:6px;}}
.verdict .sub span {{color:{C_MUTED};}}
.verdict .ico {{width:64px;height:64px;border-radius:50%;display:grid;place-items:center;font-size:30px;
  background:color-mix(in srgb,var(--v) 18%,transparent);border:2px solid var(--v);flex:none;}}
/* jauge score / seuil */
.gauge {{margin:16px 0 4px;}}
.gtrack {{position:relative;height:14px;border-radius:999px;background:linear-gradient(90deg,{C_OK} 0%,{C_OK} var(--t),{C_BAD} var(--t),{C_BAD} 100%);opacity:.9;}}
.gmark {{position:absolute;top:-6px;width:4px;height:26px;border-radius:2px;background:#fff;box-shadow:0 0 0 3px {C_BG};transform:translateX(-50%);}}
.gthr {{position:absolute;top:-4px;height:22px;border-left:2px dashed {C_TEXT};}}
.glab {{display:flex;justify-content:space-between;font-size:12px;color:{C_MUTED};margin-top:8px;}}
/* étapes du pipeline */
.steps {{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:8px 0 18px;}}
.step {{border:1px solid {C_LINE};border-radius:12px;background:{C_PANEL};padding:12px 14px;position:relative;}}
.step i {{font-style:normal;font-family:'JetBrains Mono',monospace;font-size:12px;color:{C_ACCENT};font-weight:700;}}
.step b {{display:block;font-size:14.5px;margin:4px 0 3px;color:{C_TEXT};}}
.step p {{margin:0;font-size:12.5px;color:{C_MUTED};line-height:1.45;}}
/* tableaux */
table.t {{width:100%;border-collapse:collapse;font-size:14px;border:none !important;}}
table.t tr, table.t th, table.t td {{border-left:none !important;border-right:none !important;border-top:none !important;background:transparent !important;}}
table.t th {{text-align:left;font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:{C_MUTED};
  border-bottom:1px solid {C_LINE};padding:8px 10px;font-weight:700;}}
table.t td {{border-bottom:1px solid {C_LINE};padding:9px 10px;color:{C_TEXT};font-variant-numeric:tabular-nums;}}
.badge {{display:inline-grid;place-items:center;min-width:24px;height:24px;border-radius:6px;font-weight:700;font-size:12.5px;
  background:rgba(244,63,94,.15);color:{C_BAD};border:1px solid rgba(244,63,94,.5);}}
.bar {{height:8px;border-radius:999px;background:{C_LINE};overflow:hidden;min-width:80px;}}
.bar > div {{height:100%;background:{C_ACCENT};}}
.legend {{height:10px;border-radius:999px;margin:6px 0 2px;
  background:linear-gradient(90deg,#30123b,#4686fb,#1ae4b6,#a2fc3c,#fabb39,#e4460a,#7a0403);}}
.foot {{color:{C_MUTED};font-size:12.5px;}}
.stTabs [data-baseweb="tab-list"] {{gap:6px;}}
.stTabs [data-baseweb="tab"] {{background:{C_PANEL};border:1px solid {C_LINE};border-radius:10px 10px 0 0;padding:8px 16px;}}
[data-testid="stImageCaption"], [data-testid="caption"] {{color:{C_MUTED} !important;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Figures Matplotlib accordées au thème sombre.
plt.rcParams.update({"figure.facecolor": C_PANEL, "axes.facecolor": C_PANEL, "axes.edgecolor": C_LINE,
                     "axes.labelcolor": C_MUTED, "xtick.color": C_MUTED, "ytick.color": C_MUTED,
                     "text.color": C_TEXT, "axes.titlecolor": C_TEXT, "grid.color": C_LINE,
                     "legend.facecolor": C_PANEL, "legend.edgecolor": C_LINE, "font.size": 10})


def html(s: str, where=st):
    """Affiche du HTML. Les chaînes sont écrites sans indentation : sinon Markdown y verrait du code."""
    where.markdown(s, unsafe_allow_html=True)


# st.cache_resource : la configuration et les modèles ne sont chargés qu'une fois,
# pas à chaque interaction avec la page.
@st.cache_resource
def get_config():
    return load_config()


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_inspector(path: str):
    return Inspector(path, get_config())


@st.cache_data
def get_eval():
    """Tableaux de l'évaluation finale (notebook 06 / evaluate.py), ou None s'ils n'existent pas."""
    names = {"image": "metriques_image.csv", "pixel": "metriques_pixel.csv", "defaut": "auroc_par_defaut.csv"}
    if not all((EVAL_DIR / f).exists() for f in names.values()):
        return None
    return {k: pd.read_csv(EVAL_DIR / f) for k, f in names.items()}


# Streamlit affiche en RGB, OpenCV lit en BGR.
def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def fr(x: float, d: int = 2) -> str:
    """Nombre au format français (virgule décimale)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def overlay(img_rgb: np.ndarray, heat: np.ndarray, vmax: float = 8.0, alpha: float = 0.5) -> np.ndarray:
    """Carte de chaleur (z-score borné à [0, vmax]) en couleurs « turbo », mélangée à l'image."""
    v = (np.clip(heat, 0, vmax) / vmax * 255).astype(np.uint8)
    col = cv2.cvtColor(cv2.applyColorMap(v, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    # Les zones normales (z proche de 0) restent presque transparentes.
    a = (alpha * np.clip(heat / 3.0, 0.0, 1.0))[..., None]
    return (img_rgb * (1 - a) + col * a).astype(np.uint8)


def kpi(label: str, value: str, note: str = "") -> str:
    return f"<div class='kpi'><span>{label}</span><b class='mono'>{value}</b><small>{note}</small></div>"


# --------------------------------------------------------------------------- #
# Barre latérale : paramètres
# --------------------------------------------------------------------------- #
cfg = get_config()
html("<div style='display:flex;gap:10px;align-items:center;margin:4px 0 14px'>"
     "<div class='logo' style='width:34px;height:34px;font-size:17px'>🔍</div>"
     "<div><b style='font-size:15px'>Poste d'inspection</b><br>"
     f"<span style='font-size:12px;color:{C_MUTED}'>MVTec AD · Sujet 16</span></div></div>", st.sidebar)
st.sidebar.markdown("##### 1 · Produit et modèle")
category = st.sidebar.selectbox("Catégorie", cfg["data"]["categories"],
                                format_func=lambda c: f"{CAT_LABEL.get(c, c)} ({c})")
model_name = st.sidebar.radio("Modèle", list(MODELS), horizontal=True)
model_path = MODELS[model_name](category)

st.sidebar.markdown("##### 2 · Image à inspecter")
uploaded = st.sidebar.file_uploader("Importer une image", type=[e.strip(".") for e in IMG_EXT])

# Liste déroulante des images de test MVTec de la catégorie choisie.
example = None
test_dir = PROJECT_ROOT / cfg["data"]["root"] / category / "test"
if test_dir.is_dir():
    examples = sorted(p for p in test_dir.glob("*/*") if p.suffix.lower() in IMG_EXT)
    if examples:
        choice = st.sidebar.selectbox("…ou une image de test MVTec",
                                      ["(aucune)"] + [f"{p.parent.name}/{p.name}" for p in examples])
        if choice != "(aucune)":
            example = test_dir / choice

html(f"<hr style='border-color:{C_LINE};margin:18px 0 12px'><div class='foot'><b style='color:{C_TEXT}'>Équipe</b><br>"
     + "<br>".join(TEAM) + "<br><br>Apprentissage sur images saines uniquement · méthodes du cours de vision par ordinateur.</div>",
     st.sidebar)

# --------------------------------------------------------------------------- #
# Barre de titre
# --------------------------------------------------------------------------- #
model_ok = model_path.exists()
insp = get_inspector(str(model_path)) if model_ok else None
thr_chip = f"<span class='chip'>Seuil <b class='mono'>{fr(insp.det.threshold_)}</b></span>" if insp else ""
status = ("<span class='chip'><span class='dot'></span>Modèle chargé</span>" if model_ok else
          f"<span class='chip'><span class='dot' style='background:{C_BAD};box-shadow:0 0 8px {C_BAD}'></span>Modèle absent</span>")
html("<div class='topbar'><div class='brand'><div class='logo'>🔍</div><div>"
     "<h1>Détection d'anomalies visuelles</h1>"
     "<p>Contrôle qualité automatique · appris sur des pièces saines, il repère et localise tout écart</p></div></div>"
     f"<div class='chips'><span class='chip'>Produit <b>{escape(CAT_LABEL.get(category, category))}</b></span>"
     f"<span class='chip'>Modèle <b>{escape(model_name)}</b></span>{thr_chip}{status}</div></div>")

# Le modèle doit avoir été entraîné avant (train.py ou save_models.py).
if not model_ok:
    st.error(f"Modèle introuvable : `{model_path.relative_to(PROJECT_ROOT)}`.  \n"
             + ("Lancez d'abord `python save_models.py`." if model_name == "Isolation Forest"
                else "Lancez d'abord `python train.py --all`."))
    st.stop()

det = insp.det
ev = get_eval()


def performance_panel(where=st):
    """Performances du détecteur du projet (One-Class SVM) sur le test de la catégorie choisie."""
    if ev is None:
        where.info("Tableaux d'évaluation absents : lancez `python evaluate.py --all`.")
        return
    im = ev["image"].set_index("catégorie").loc[category]
    px = ev["pixel"].set_index("catégorie").loc[category]
    html("<div class='kpis'>"
         + kpi("AUROC image", fr(im["AUROC"], 3), "0,5 = hasard · 1 = parfait")
         + kpi("F1", fr(im["F1"], 3), f"précision {fr(im['précision'], 2)} · rappel {fr(im['rappel'], 2)}")
         + kpi("Défauts détectés", f"{int(im['VP'])}/{int(im['VP'] + im['FN'])}", "images défectueuses du test")
         + kpi("Fausses alarmes", f"{int(im['FP'])}/{int(im['FP'] + im['VN'])}", "images saines rejetées")
         + kpi("AUROC pixel", fr(px["AUROC pixel"], 3), "localisation du défaut")
         + "</div>", where)
    d = ev["defaut"][ev["defaut"]["catégorie"] == category]
    rows = "".join(f"<tr><td>{escape(r['défaut'])}</td><td class='mono'>{fr(r['AUROC'], 3)}</td>"
                   f"<td><div class='bar'><div style='width:{100 * r['AUROC']:.0f}%'></div></div></td>"
                   f"<td class='mono'>{fr(r['surface médiane %'], 2)} %</td></tr>" for _, r in d.iterrows())
    html("<div class='card'><h4>AUROC par type de défaut</h4><table class='t'><tr><th>défaut</th><th>AUROC</th>"
         f"<th></th><th>surface médiane</th></tr>{rows}</table></div>", where)
    where.caption("Chiffres du notebook 06 (détecteur One-Class SVM du projet, jeu de test MVTec AD). "
                  "Les petits défauts (moins de 1 % de l'image) sont les plus difficiles.")


# Image importée (décodée depuis les octets) ou image de test choisie.
if uploaded is not None:
    raw = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    name = uploaded.name
elif example is not None:
    raw = load_image(example)
    name = f"{example.parent.name}/{example.name}"
else:
    # Écran d'accueil : la méthode en 5 étapes et les performances de la catégorie.
    html("<div class='card' style='margin-bottom:14px'><h4>Comment ça marche</h4>"
         "<div class='steps'>"
         "<div class='step'><i>01</i><b>Prétraitement</b><p>Gris 256×256, filtre médian, normalisation de l'éclairage, alignement de l'objet.</p></div>"
         "<div class='step'><i>02</i><b>Zones</b><p>225 zones qui se chevauchent (961 pour la noisette).</p></div>"
         "<div class='step'><i>03</i><b>Caractéristiques</b><p>Histogramme, statistiques, gradient de Sobel, écart à la référence.</p></div>"
         "<div class='step'><i>04</i><b>Modèle</b><p>One-Class SVM appris sur des pièces saines ; seuil au 95e centile.</p></div>"
         "<div class='step'><i>05</i><b>Décision</b><p>NORMALE ou ANOMALIE, carte de chaleur et régions du défaut.</p></div>"
         "</div><p class='foot' style='margin:0'>⬅️ Choisissez une image dans le panneau de gauche pour lancer l'inspection.</p></div>")
    html(f"<h3 style='margin:8px 0 0'>Performances · {escape(CAT_LABEL.get(category, category))}</h3>")
    performance_panel()
    st.stop()

if raw is None:
    st.error("Impossible de lire cette image.")
    st.stop()

# Analyse complète par le code du projet (src/inference.py).
with st.spinner("Analyse en cours…"):
    pred = insp.predict(raw)

# --------------------------------------------------------------------------- #
# Image refusée par le contrôle d'entrée : aucune décision
# --------------------------------------------------------------------------- #
if not pred.valid:
    html(f"<div class='verdict' style='--v:{C_WARN}'><div class='ico'>⚠️</div><div><div class='big'>IMAGE INVALIDE</div>"
         f"<div class='sub'>Aucune décision : {escape(pred.invalid_reason)}.<br>"
         f"<span>Vérifiez que l'image correspond bien au produit « {escape(category)} ».</span></div></div></div>")
    a, b = st.columns(2)
    a.image(rgb(pred.original), caption="image importée", width="stretch")
    b.image(pred.aligned, caption="après prétraitement", width="stretch", clamp=True)
    st.stop()

# --------------------------------------------------------------------------- #
# 1. Décision : bandeau, jauge score / seuil, chiffres clés
# --------------------------------------------------------------------------- #
v_col = C_BAD if pred.is_anomaly else C_OK
v_ico = "✕" if pred.is_anomaly else "✓"
v_txt = ("Écart à la normale détecté : la pièce doit être écartée." if pred.is_anomaly
         else "Aucun écart significatif : la pièce est conforme.")
html(f"<div class='verdict' style='--v:{v_col}'><div class='ico' style='color:{v_col}'>{v_ico}</div><div>"
     f"<div class='big'>{pred.label}</div><div class='sub'>{v_txt}<br>"
     f"<span class='mono'>{escape(name)}</span></div></div></div>")

# Jauge : position du score et du seuil sur la même échelle.
lo = min(0.0, pred.score) - 0.5
hi = max(pred.score, pred.threshold) * 1.25 + 0.5
pos = lambda x: 100 * (x - lo) / (hi - lo)
html(f"<div class='gauge'><div class='gtrack' style='--t:{pos(pred.threshold):.1f}%'>"
     f"<div class='gthr' style='left:{pos(pred.threshold):.1f}%'></div>"
     f"<div class='gmark' style='left:{pos(pred.score):.1f}%'></div></div>"
     f"<div class='glab'><span>normal</span><span>score <b class='mono' style='color:{C_TEXT}'>{fr(pred.score)}</b> · "
     f"seuil <b class='mono' style='color:{C_TEXT}'>{fr(pred.threshold)}</b></span><span>anomalie</span></div></div>")

surf = sum(r.area_pct for r in pred.regions)
html("<div class='kpis'>"
     + kpi("Score d'anomalie", fr(pred.score), "plus haut = plus suspect")
     + kpi("Écart au seuil", ("+" if pred.score >= pred.threshold else "") + fr(pred.score - pred.threshold), "positif → ANOMALIE")
     + kpi("Régions signalées", str(len(pred.regions)), f"{fr(surf)} % de l'image")
     + kpi("Temps d'analyse", f"{pred.time_ms:.0f} ms", "image complète")
     + kpi("Alignement", f"{pred.align_info.angle:.0f}°" if pred.align_info.method != "none" else "—",
           f"méthode {pred.align_info.method}")
     + "</div>")

# --------------------------------------------------------------------------- #
# 2. Onglets : inspection, régions, caractéristiques, performances
# --------------------------------------------------------------------------- #
t_insp, t_reg, t_feat, t_perf = st.tabs(["Inspection", "Régions", "Caractéristiques", "Performances du modèle"])
orig = rgb(pred.original)

with t_insp:
    # Boîtes des régions signalées, épaisseur adaptée à la taille de l'image.
    boxed = orig.copy()
    thick = max(3, boxed.shape[0] // 160)
    for i, reg in enumerate(pred.regions, 1):
        x, y, w, h = reg.bbox
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (244, 63, 94), thick)
        cv2.putText(boxed, str(i), (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, boxed.shape[0] / 700, (244, 63, 94), thick)
    a, b, c = st.columns(3)
    a.image(boxed, caption=f"image originale {pred.original.shape[1]}×{pred.original.shape[0]} · régions signalées",
            width="stretch")
    b.image(overlay(orig, pred.heatmap), caption="carte de chaleur (z-score des zones)", width="stretch")
    pre = det.pre
    c.image(pred.aligned, width="stretch", clamp=True,
            caption=(f"vue du modèle : gris {pre.size}×{pre.size}, débruitage « {pre.denoise_method} », "
                     f"normalisation « {pre.normalize} », alignement « {pred.align_info.method} »"))
    # Légende : dégradé « turbo » de z = 0 à z = 8, repère placé à la position réelle du seuil des régions.
    p_thr = 100 * insp.z_threshold / 8.0
    html("<div class='legend'></div><div style='position:relative;height:18px;font-size:12px;color:" + C_MUTED + "'>"
         "<span style='position:absolute;left:0'>z = 0 (zone normale)</span>"
         f"<span style='position:absolute;left:{p_thr:.1f}%;transform:translateX(-50%)'>▲ z = {fr(insp.z_threshold, 0)} : régions</span>"
         "<span style='position:absolute;right:0'>z ≥ 8</span></div>")

with t_reg:
    if pred.regions:
        rows = "".join(
            f"<tr><td><span class='badge'>{i}</span></td><td class='mono'>{reg.bbox[0]}, {reg.bbox[1]}</td>"
            f"<td class='mono'>{reg.bbox[2]} × {reg.bbox[3]}</td><td class='mono'>{fr(reg.area_pct)} %</td>"
            f"<td class='mono'>({reg.centroid[0]:.0f}, {reg.centroid[1]:.0f})</td><td class='mono'>{fr(reg.peak, 1)}</td></tr>"
            for i, reg in enumerate(pred.regions, 1))
        html("<div class='card'><h4>Régions du défaut (triées par z-score maximal)</h4><table class='t'><tr><th>n°</th>"
             "<th>coin (x, y)</th><th>taille (l × h)</th><th>surface</th><th>centroïde</th><th>z max</th></tr>"
             f"{rows}</table></div>")
        st.caption(f"Carte binarisée à z > {insp.z_threshold:g}, contours (findContours), boîte (boundingRect), "
                   f"aire (contourArea), centroïde (moments). Régions de moins de {fr(insp.min_area_pct)} % ignorées.")
    elif pred.is_anomaly:
        st.info("Anomalie détectée, mais aucune région ne dépasse le seuil de localisation.")
    else:
        st.success("Image jugée normale : aucune région signalée.")

with t_feat:
    fx = det.fx
    # Coin haut-gauche de chaque zone ; par défaut on montre la zone au z-score le plus élevé.
    grid = zone_grid(pred.aligned.shape[0], fx.zone, fx.stride)
    zs = pred.zone_scores.ravel()
    top = int(np.argmax(zs))
    sub_zone, sub_orb = st.tabs(["Histogrammes des zones", "Points ORB"])
    with sub_zone:
        k = st.slider("Zone à examiner (n° de zone, la plus suspecte par défaut)", 0, len(grid) - 1, top)
        y, x = grid[k]
        view = cv2.cvtColor(pred.aligned, cv2.COLOR_GRAY2RGB)
        # Zones suspectes (z > 3) en orange, zone choisie en cyan.
        for (yy, xx), s in zip(grid, zs):
            if s > insp.z_threshold:
                cv2.rectangle(view, (int(xx), int(yy)), (int(xx) + fx.zone - 1, int(yy) + fx.zone - 1), (245, 158, 11), 1)
        cv2.rectangle(view, (int(x), int(y)), (int(x) + fx.zone - 1, int(y) + fx.zone - 1), (34, 211, 238), 2)
        l, r = st.columns([1, 1.4])
        l.image(view, width="stretch",
                caption=(f"{len(grid)} zones {fx.zone}×{fx.zone} px (pas {fx.stride}) · cyan : zone n° {k} · "
                         f"orange : zones de z-score > {insp.z_threshold:g}"))
        nb = fx.hist_bins
        patch = pred.aligned[y:y + fx.zone, x:x + fx.zone]
        # Histogramme à nb classes : (niveau x nb) >> 8 = numéro de classe ; divisé par le nombre de pixels.
        h_img = np.bincount((patch.astype(np.int32).ravel() * nb) >> 8, minlength=nb) / patch.size
        fig, ax = plt.subplots(figsize=(6, 3.4))
        centers = np.arange(nb) * (256 / nb) + 128 / nb
        ax.bar(centers, h_img, width=256 / nb * 0.8, color=v_col, alpha=0.85, label="image analysée")
        if fx.reference is not None and fx.use_residual:
            ref = fx.reference[y:y + fx.zone, x:x + fx.zone]
            h_ref = np.bincount((ref.astype(np.int32).ravel() * nb) >> 8, minlength=nb) / ref.size
            ax.step(centers, h_ref, where="mid", color=C_ACCENT, lw=1.8, label="image de référence (saine)")
        ax.set_xlabel("niveau de gris")
        ax.set_ylabel("fréquence")
        ax.set_title(f"Histogramme ({nb} classes) de la zone n° {k} · z-score {zs[k]:.1f}")
        ax.grid(axis="y", alpha=.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8)
        r.pyplot(fig, clear_figure=True)
        r.caption("Le modèle compare chaque zone aux mêmes zones des images saines (histogramme, moyenne, "
                  "écart-type, contraste, gradient de Sobel" + (", écart à la référence" if fx.use_residual else "")
                  + ") ; un z-score élevé = zone inhabituelle.")
    with sub_orb:
        # Points ORB recalculés sur l'image alignée, uniquement pour l'illustration.
        orb = make_detector("orb", fx.nfeatures)
        kp = orb.detect(pred.aligned, None)
        drawn = cv2.drawKeypoints(cv2.cvtColor(pred.aligned, cv2.COLOR_GRAY2BGR), kp, None, (238, 211, 34),
                                  cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        l, r = st.columns([1, 1])
        l.image(rgb(drawn), caption=f"{len(kp)} points ORB détectés (max {fx.nfeatures})", width="stretch")
        r.markdown(
            "- ORB = détecteur FAST + descripteur binaire BRIEF orienté (256 bits).\n"
            "- Réglages du projet : `fastThreshold=7` (images peu contrastées), patch 15 px.\n"
            "- Les cercles indiquent l'échelle et l'orientation de chaque point.\n"
            + ("- Le détecteur retenu pour cette catégorie utilise **les caractéristiques de zones** "
               "(le critère de sélection n'a pas retenu le score global ORB/SIFT) : "
               "ces points sont affichés à titre illustratif."
               if det.global_model is None else "- Les descripteurs ORB/SIFT alimentent le score global."))

with t_perf:
    if model_name != "One-Class SVM":
        st.caption("Les chiffres ci-dessous sont ceux du détecteur du projet (One-Class SVM), "
                   "pas du modèle Isolation Forest sélectionné.")
    performance_panel()

html(f"<p class='foot' style='margin-top:22px'>Modèle : {escape(str(det.info.get('zone', '')))} · agrégation "
     f"{escape(str(det.info.get('agrégation', '')))} · seuil = {escape(str(det.info.get('seuil', '')))}</p>")
