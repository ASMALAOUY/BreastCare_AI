# Étudiante B : fonctions partagées par les deux
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, fbeta_score

def charger(fichier):
    df = pd.read_csv(fichier)
    return df.drop(columns="diagnosis"), df["diagnosis"]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f2 = make_scorer(fbeta_score, beta=2)   # le recall compte plus que la précision
metriques = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
             "f1": "f1", "roc_auc": "roc_auc", "f2": f2}

def evaluer(modele, X, y):
    scores = cross_validate(modele, X, y, cv=cv, scoring=metriques)
    return {m: round(scores[f"test_{m}"].mean(), 4) for m in metriques}
