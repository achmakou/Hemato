import os
import joblib
import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Outil Clinique PFE — Prédiction Anémie (Hb)",
    page_icon="🩸",
    layout="wide",
)

# Recherche automatique du modèle (compatible Streamlit Cloud et local)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

CHEMIN_MODELE = os.path.join(BASE_DIR, "modele_hb_pfe.joblib")

@st.cache_resource
def charger_hb():
    if not os.path.exists(CHEMIN_MODELE):
        st.error(
            f"❌ Fichier introuvable : `{CHEMIN_MODELE}`.\n\n"
            "Assure-toi que **`modele_hb_pfe.joblib`** est placé dans le même dossier que **`app_pfe.py`**."
        )
        st.stop()
    return joblib.load(CHEMIN_MODELE)

art_hb = charger_hb()
m_hb = art_hb["model"]
f_hb = art_hb["features"]
RMSE, MAE = art_hb["rmse"], art_hb["mae"]

st.title("🩸 Outil d'Aide à la Décision Clinique : Anémie (Hb)")
st.caption(
    f"Inférence directe via **HistGradientBoostingRegressor** entraîné sur `DATA_nouvel.xlsx` — "
    f"**N = {art_hb['n_cures']} cures ({art_hb['n_patientes']} patientes)** | "
    f"**MAE Bootstrap = {MAE:.3f} g/dL** | **RMSE Bootstrap = {RMSE:.3f} g/dL**"
)
st.divider()

c1, c2 = st.columns(2)
with c1:
    st.subheader("1. Biologie & Calendrier (Cure N-1 / N-2)")
    hb_base = st.number_input("Hb initiale (Hb_baseline, g/dL)", 5.0, 18.0, 12.5, step=0.1)
    hb_lag2 = st.number_input("Hb avant-dernière cure (Hb_lag2, g/dL)", 5.0, 18.0, 11.0, step=0.1)
    hb_lag1 = st.number_input("Hb dernière cure (Hb_lag1, g/dL)", 5.0, 18.0, 9.2, step=0.1)
    cc1, cc2 = st.columns(2)
    cure = cc1.number_input("Cure à venir", 1, 20, 3, step=1)
    intervalle = cc2.number_input("Intervalle (jours)", 7, 60, 21, step=1)
    ecog = st.selectbox(
        "Score ECOG (N-1)",
        options=[0, 1, 2, 3],
        index=2,
        format_func=lambda x: {
            0: "0 — Activité normale",
            1: "1 — Symptomatique, ambulatoire",
            2: "2 — Alité < 50 % du temps",
            3: "3 — Alité > 50 % du temps",
        }[x],
    )

with c2:
    st.subheader("2. Chimiothérapie Reçue & Cumulée (Lag 1)")
    anthra = st.checkbox("Anthracyclines reçues (N-1)")
    cumul_anthra = st.number_input(
        "Nombre cumulé de cures avec Anthracyclines", 0, 15, 1 if anthra else 0, step=1
    )
    cumul_carbo = st.number_input(
        "Nombre cumulé de cures avec Carboplatine", 0, 15, 2, step=1
    )
    taxanes = st.checkbox("Taxanes reçus (N-1)", value=True)
    docetaxel = st.checkbox("Dont Docétaxel (N-1)", value=False)

def predire_hb(p):
    c = int(p["cure"])
    h1 = float(p["Hb_lag1"]) if c > 1 else np.nan
    h2 = float(p["Hb_lag2"]) if c > 2 else np.nan
    dh = (h1 - h2) if c > 2 else np.nan
    vect = {
        "Hb_lag1": h1,
        "Hb_baseline": float(p["Hb_baseline"]),
        "cure": float(c),
        "cumul_Anthracyclines_lag1": float(p["cumul_Anthracyclines_lag1"]),
        "intervalle_jours_num": float(p["intervalle_jours_num"]),
        "delta_Hb": dh,
        "ECOG_lag1": float(p["ECOG_lag1"]),
        "Taxanes_lag1": float(p["Taxanes_lag1"]),
        "cumul_Carboplatine_lag1": float(p["cumul_Carboplatine_lag1"]),
        "Anthracyclines_lag1": float(p["Anthracyclines_lag1"]),
        "Docetaxel_lag1": float(p["Docetaxel_lag1"]),
    }
    return float(m_hb.predict(np.array([[vect[f] for f in f_hb]], dtype=float))[0])

base_hb = {
    "Hb_baseline": hb_base,
    "Hb_lag2": hb_lag2,
    "Hb_lag1": hb_lag1,
    "cure": cure,
    "intervalle_jours_num": intervalle,
    "ECOG_lag1": ecog,
    "Anthracyclines_lag1": 1.0 if anthra else 0.0,
    "cumul_Anthracyclines_lag1": cumul_anthra,
    "cumul_Carboplatine_lag1": cumul_carbo,
    "Taxanes_lag1": 1.0 if taxanes else 0.0,
    "Docetaxel_lag1": 1.0 if docetaxel else 0.0,
}
pred_hb_act = predire_hb(base_hb)
diff = (pred_hb_act - hb_lag1) if cure > 1 else (pred_hb_act - hb_base)

st.divider()
r1, r2 = st.columns([1, 1.5])
with r1:
    st.metric(
        label=f"Hb Prédite — Cure {cure}",
        value=f"{pred_hb_act:.2f} g/dL",
        delta=f"{diff:+.2f} g/dL vs Cure {max(1, cure - 1)}",
    )
    st.caption(
        f"Intervalle (±{RMSE:.2f} g/dL) : "
        f"**{pred_hb_act - RMSE:.2f} – {pred_hb_act + RMSE:.2f} g/dL**"
    )

with r2:
    if pred_hb_act < 8.0:
        st.error("🚨 **Grade 3+ : Anémie Sévère (< 8,0 g/dL)** — Risque élevé.")
    elif pred_hb_act < 10.0:
        st.warning("⚠️ **Grade 2 : Anémie Modérée (8,0 – 10,0 g/dL)** — Surveillance NFS rapprochée.")
    else:
        st.success("✅ **Satisfaisant (≥ 10,0 g/dL)** — Maintien attendu.")

st.subheader("🔄 Simulateur Contrefactuel Multi-Mesures (Hb)")
cf1, cf2 = st.columns([1.2, 1])
with cf1:
    cf_rep = st.checkbox("1. Reporter la cure de +7 jours (intervalle ≥ 28j)", value=True)
    cf_st_a = st.checkbox("2. Suspendre les Anthracyclines (Anthracyclines_lag1 = 0)")
    cf_st_t = st.checkbox("3. Suspendre Taxanes / Docétaxel (Taxanes_lag1 = 0)", value=True)
    cf_ecog = st.checkbox("4. Soins de support / Nutrition (ECOG_lag1 = 0)")
    cf_no_c = st.checkbox("5. Schéma sans cumul Carboplatine (cumul_Carboplatine_lag1 = 0)")

cf_hb = dict(base_hb)
nb_mesures = 0
if cf_rep:
    cf_hb["intervalle_jours_num"] = max(28, intervalle + 7)
    nb_mesures += 1
if cf_st_a:
    cf_hb["Anthracyclines_lag1"] = 0.0
    nb_mesures += 1
if cf_st_t:
    cf_hb["Taxanes_lag1"] = 0.0
    cf_hb["Docetaxel_lag1"] = 0.0
    nb_mesures += 1
if cf_ecog:
    cf_hb["ECOG_lag1"] = 0.0
    nb_mesures += 1
if cf_no_c:
    cf_hb["cumul_Carboplatine_lag1"] = 0.0
    nb_mesures += 1

pred_hb_cf = predire_hb(cf_hb)
gain = pred_hb_cf - pred_hb_act

with cf2:
    st.info(f"**Résultat combiné ({nb_mesures} mesure(s) sélectionnée(s))**")
    m1, m2 = st.columns(2)
    m1.metric("Sans modification", f"{pred_hb_act:.2f} g/dL")
    m2.metric("Avec mesures", f"{pred_hb_cf:.2f} g/dL", delta=f"{gain:+.2f} g/dL")

if cure > 2:
    x_lbl = ["Baseline", f"Cure {cure - 2}", f"Cure {cure - 1}", f"Cure {cure}"]
    y_act = [hb_base, hb_lag2, hb_lag1, pred_hb_act]
elif cure == 2:
    x_lbl = ["Baseline", "Cure 1", "Cure 2"]
    y_act = [hb_base, hb_lag1, pred_hb_act]
else:
    x_lbl = ["Baseline", "Cure 1"]
    y_act = [hb_base, pred_hb_act]

fig = go.Figure()
fig.add_hline(y=10.0, line_dash="dot", line_color="orange", annotation_text="Seuil Grade 2 (10 g/dL)")
fig.add_hline(y=8.0, line_dash="dot", line_color="red", annotation_text="Seuil Grade 3 (8 g/dL)")
fig.add_trace(go.Scatter(
    x=x_lbl, y=y_act, mode="lines+markers+text", name="Trajectoire actuelle",
    text=[f"{v:.2f}" for v in y_act], textposition="top center",
    line=dict(color="#0284c7", width=3),
))
if nb_mesures > 0 and abs(gain) > 0.01:
    fig.add_trace(go.Scatter(
        x=[x_lbl[-2], x_lbl[-1]], y=[y_act[-2], pred_hb_cf],
        mode="lines+markers+text", name="Scénario contrefactuel",
        text=["", f"{pred_hb_cf:.2f}"], textposition="bottom center",
        line=dict(color="#10b981", width=3, dash="dash"),
    ))
fig.update_layout(
    height=340, yaxis_title="Hémoglobine (g/dL)", yaxis_range=[5.5, 16.0],
    margin=dict(l=20, r=20, t=30, b=20),
)
st.plotly_chart(fig, use_container_width=True)
