"""Chargement du modèle, validation, prédiction et explication SHAP."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import shap

RACINE = Path(__file__).resolve().parents[1]
DATA = RACINE / "data"
modele = joblib.load(RACINE / "models" / "model.joblib")
train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
colonnes = list(modele.feature_names_in_)
resultats_cv = pd.concat([pd.read_csv(DATA / "resultats_A.csv"),
                          pd.read_csv(DATA / "resultats_B.csv")]).sort_values("f2", ascending=False)

SEUIL = json.loads((RACINE / "models" / "seuil.json").read_text())["seuil"]

def classer(X):
    return (modele.predict_proba(X)[:, 1] >= SEUIL).astype(int)

def valider(df):
    """Retourne les 30 colonnes en nombres, ou lève ValueError avec un message clair."""
    manquantes = [c for c in colonnes if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {', '.join(manquantes[:5])}")
    X = df[colonnes].apply(pd.to_numeric, errors="coerce")
    if X.empty or X.isna().any().any() or X.isin([float("inf")]).any().any():
        raise ValueError("Fichier vide, ou valeurs manquantes ou non numériques.")
    if (X < 0).any().any():
        raise ValueError("Les mesures ne peuvent pas être négatives.")
    return X

def predire(df):
    X = valider(df)
    proba = modele.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "Prédiction": ["Maligne" if p == 1 else "Bénigne" for p in proba >= SEUIL],
        "Probabilité maligne (%)": (proba * 100).round(1),
    }, index=X.index)

def _proba(X):
    return modele.predict_proba(pd.DataFrame(X, columns=colonnes))[:, 1]

@lru_cache(maxsize=1)
def _explainer():
    return shap.Explainer(_proba, shap.sample(train[colonnes], 100, random_state=42))

def expliquer(df):
    return _explainer()(valider(df).iloc[:1])[0]
