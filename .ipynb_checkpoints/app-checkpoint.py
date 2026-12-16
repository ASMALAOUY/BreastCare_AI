# Étudiante B : application Web (lancer avec : streamlit run app.py)
import joblib
import pandas as pd
import streamlit as st

st.title("BreastCare AI")
st.warning("Projet académique : ne remplace pas un diagnostic médical.")

modele = joblib.load("model.joblib")
colonnes = list(modele.feature_names_in_)
fichier = st.file_uploader("Fichier CSV contenant les 30 variables", type="csv")

if fichier:
    df = pd.read_csv(fichier)
    manquantes = [c for c in colonnes if c not in df.columns]
    if manquantes:
        st.error(f"Colonnes manquantes : {manquantes}")
    elif df[colonnes].isna().any().any():
        st.error("Le fichier contient des valeurs manquantes.")
    else:
        proba = modele.predict_proba(df[colonnes])[:, 1]
        pred = modele.predict(df[colonnes])
        st.dataframe(pd.DataFrame({
            "Prédiction": ["Maligne" if p == 1 else "Bénigne" for p in pred],
            "Probabilité maligne": proba.round(3),
        }))
