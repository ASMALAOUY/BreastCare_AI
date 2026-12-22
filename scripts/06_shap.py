# Étudiante A : interprétation du modèle
import joblib
import shap
import matplotlib.pyplot as plt
from commun import charger

modele = joblib.load("models/model.joblib")
X_train, _ = charger("data/train.csv")
X_test, _ = charger("data/test.csv")

def proba_maligne(X):
    return modele.predict_proba(X)[:, 1]

explainer = shap.Explainer(proba_maligne, shap.sample(X_train, 100, random_state=42))
valeurs = explainer(X_test)
shap.plots.beeswarm(valeurs, max_display=12, show=False)
plt.savefig("figures/fig_shap.png", bbox_inches="tight"); plt.close()
