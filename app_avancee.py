# Lancer avec : streamlit run app_avancee.py
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score

st.set_page_config(page_title="BreastCare AI", page_icon="🎗️", layout="wide")

@st.cache_resource
def charger_modele():
    return joblib.load("model.joblib")

@st.cache_data
def charger_donnees():
    return pd.read_csv("train.csv"), pd.read_csv("test.csv")

modele = charger_modele()
train, test = charger_donnees()
colonnes = list(modele.feature_names_in_)

def proba(X):
    return modele.predict_proba(pd.DataFrame(X, columns=colonnes))[:, 1]

def resultats(X):
    return pd.DataFrame({
        "Prédiction": ["Maligne" if p == 1 else "Bénigne" for p in modele.predict(X[colonnes])],
        "Probabilité maligne (%)": (proba(X[colonnes]) * 100).round(1),
    }, index=X.index)

st.title("🎗️ BreastCare AI")
st.caption("Aide à la classification des tumeurs mammaires par Machine Learning")
st.warning("Projet académique : ne remplace pas un diagnostic médical.")

t1, t2, t3, t4 = st.tabs(["🔍 Analyse d'un cas", "📁 Fichier CSV", "📊 Données", "🏆 Performances"])

with t1:
    i = st.selectbox("Choisir un cas d'exemple (jeu de test)", range(len(test)),
                     format_func=lambda k: f"Cas n° {k + 1}")
    st.caption("Vous pouvez modifier les mesures pour voir l'effet sur la prédiction.")
    valeurs = {}
    for suffixe, titre in [("_mean", "Moyennes"), ("_se", "Erreurs standard"), ("_worst", "Pires valeurs")]:
        with st.expander(titre, expanded=suffixe == "_mean"):
            zones = st.columns(5)
            for n, c in enumerate([c for c in colonnes if c.endswith(suffixe)]):
                valeurs[c] = zones[n % 5].number_input(
                    c.replace(suffixe, ""), min_value=0.0, value=float(test.loc[i, c]),
                    format="%.5f", key=f"{c}_{i}")
    cas = pd.DataFrame([valeurs])[colonnes]
    r = resultats(cas).iloc[0]
    a, b = st.columns(2)
    a.metric("Prédiction du modèle", r["Prédiction"])
    b.metric("Probabilité maligne", f"{r['Probabilité maligne (%)']} %")
    st.progress(float(proba(cas)[0]))

    if st.button("Expliquer cette prédiction", type="primary"):
        with st.spinner("Calcul SHAP..."):
            explainer = shap.Explainer(proba, shap.sample(train[colonnes], 100, random_state=42))
            sv = explainer(cas)
            shap.plots.waterfall(sv[0], max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("Rouge : augmente la probabilité maligne. Bleu : la diminue.")

with t2:
    st.download_button("Télécharger un fichier d'exemple",
                       test[colonnes].head(10).to_csv(index=False), "exemple.csv", "text/csv")
    fichier = st.file_uploader("Fichier CSV contenant les 30 variables", type="csv")
    if fichier:
        df = pd.read_csv(fichier)
        manquantes = [c for c in colonnes if c not in df.columns]
        if manquantes:
            st.error(f"Colonnes manquantes : {manquantes}")
        elif df.empty or df[colonnes].apply(pd.to_numeric, errors="coerce").isna().any().any():
            st.error("Le fichier est vide ou contient des valeurs manquantes ou non numériques.")
        else:
            res = resultats(df)
            a, b = st.columns(2)
            a.metric("Cas analysés", len(res))
            b.metric("Prédits malins", int((res["Prédiction"] == "Maligne").sum()))
            st.dataframe(res)
            st.download_button("Télécharger les résultats", res.to_csv(index=False),
                               "resultats.csv", "text/csv")

with t3:
    st.subheader("Données d'entraînement")
    noms = train["diagnosis"].map({0: "Bénigne", 1: "Maligne"})
    st.bar_chart(noms.value_counts())
    x = st.selectbox("Axe X", colonnes, index=0)
    y = st.selectbox("Axe Y", colonnes, index=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    for nom in ["Bénigne", "Maligne"]:
        ax.scatter(train.loc[noms == nom, x], train.loc[noms == nom, y], label=nom, alpha=0.6)
    ax.set_xlabel(x); ax.set_ylabel(y); ax.legend()
    st.pyplot(fig, clear_figure=True)

with t4:
    st.subheader("Comparaison des modèles (validation croisée)")
    tab = pd.concat([pd.read_csv("resultats_A.csv"), pd.read_csv("resultats_B.csv")])
    st.dataframe(tab.sort_values("f2", ascending=False), hide_index=True)
    st.subheader("Modèle choisi sur le jeu de test")
    y_vrai, y_pred = test["diagnosis"], modele.predict(test[colonnes])
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{accuracy_score(y_vrai, y_pred):.1%}")
    b.metric("Precision", f"{precision_score(y_vrai, y_pred):.1%}")
    c.metric("Recall", f"{recall_score(y_vrai, y_pred):.1%}")
    fig, ax = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay.from_predictions(y_vrai, y_pred, display_labels=["B", "M"], ax=ax)
    st.pyplot(fig)
