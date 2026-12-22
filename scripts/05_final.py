# Ensemble : choix sur la validation croisée, puis une seule évaluation sur le test
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from commun import charger

tableau = pd.concat([pd.read_csv("data/resultats_A.csv"), pd.read_csv("data/resultats_B.csv")])
tableau = tableau.sort_values("f2", ascending=False)
print(tableau.to_string(index=False))

meilleurs = {**joblib.load("models/modeles_A.joblib"), **joblib.load("models/modeles_B.joblib")}
nom = tableau.iloc[0]["modele"]
modele = meilleurs[nom]                      # déjà entraîné sur tout le train

X_test, y_test = charger("data/test.csv")
print("\nModèle choisi :", nom)
print(classification_report(y_test, modele.predict(X_test), target_names=["B", "M"]))
print("ROC-AUC :", roc_auc_score(y_test, modele.predict_proba(X_test)[:, 1]))

ConfusionMatrixDisplay.from_estimator(modele, X_test, y_test, display_labels=["B", "M"])
plt.savefig("figures/fig_confusion.png", bbox_inches="tight"); plt.close()
RocCurveDisplay.from_estimator(modele, X_test, y_test)
plt.savefig("figures/fig_roc.png", bbox_inches="tight"); plt.close()

joblib.dump(modele, "models/model.joblib")
