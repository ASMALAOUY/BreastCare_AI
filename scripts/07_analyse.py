# Analyse avancée (entraînement uniquement, le test ne sert qu'à la fin)
import json, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.calibration import CalibrationDisplay
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import *
from sklearn.model_selection import *
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from commun import charger, cv, f2

X, y = charger("data/train.csv"); Xt, yt = charger("data/test.csv")
modele = joblib.load("models/model.joblib")
def sauver(nom): plt.tight_layout(); plt.savefig(f"figures/{nom}.png", dpi=110); plt.show(); plt.close()
# %% Stabilité des modèles : moyenne et écart-type
tous = {**joblib.load("models/modeles_A.joblib"), **joblib.load("models/modeles_B.joblib"),
        "MLP (réseau de neurones)": make_pipeline(StandardScaler(), MLPClassifier((32,), alpha=0.1, max_iter=3000, random_state=42))}
lignes = []
for nom, m in tous.items():
    s = cross_val_score(m, X, y, cv=cv, scoring=f2)
    lignes.append((nom, s.mean(), s.std()))
stab = pd.DataFrame(lignes, columns=["modele", "f2", "ecart_type"]).sort_values("f2", ascending=False).round(4)
stab.to_csv("data/stabilite.csv", index=False); print(stab.to_string(index=False))
# %% Validation croisée imbriquée (SVM)
grille = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}
s = cross_val_score(GridSearchCV(make_pipeline(StandardScaler(), SVC()), grille, cv=cv, scoring=f2),
                    X, y, cv=StratifiedKFold(5, shuffle=True, random_state=7), scoring=f2)
print(f"F2 imbriqué : {s.mean():.3f} ± {s.std():.3f}")
# %% Choix du seuil sur les probabilités de validation croisée
p = cross_val_predict(modele, X, y, cv=cv, method="predict_proba")[:, 1]
seuils = np.arange(0.05, 0.96, 0.01)
# Règle médicale : le seuil le plus haut qui garde un recall d'au moins 97 %
seuil = round(float(max(t for t in seuils if recall_score(y, p >= t) >= 0.97)), 2)
json.dump({"seuil": seuil}, open("models/seuil.json", "w"))
print("Seuil retenu :", seuil)
for t in (0.5, seuil):
    for nom, yy, pp in [("CV train", y, p), ("Test", yt, modele.predict_proba(Xt)[:, 1])]:
        tn, fp, fn, tp = confusion_matrix(yy, pp >= t).ravel()
        print(f"{nom} seuil {t}: FN={fn} FP={fp} recall={tp/(tp+fn):.3f} precision={tp/(tp+fp):.3f}")
PrecisionRecallDisplay.from_predictions(y, p); sauver("fig_precision_recall")
CalibrationDisplay.from_predictions(y, p, n_bins=8); sauver("fig_calibration")
# %% Courbe d'apprentissage
LearningCurveDisplay.from_estimator(modele, X, y, cv=cv, scoring="recall", train_sizes=np.linspace(.2, 1, 6),
                                    shuffle=True, random_state=42); sauver("fig_apprentissage")
# %% ACP et K-Means
Z = StandardScaler().fit_transform(X)
acp = PCA(2, random_state=42); P = acp.fit_transform(Z)
groupes = KMeans(2, n_init=10, random_state=42).fit_predict(Z)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, c, titre in [(ax[0], y, "Diagnostic réel"), (ax[1], groupes, "Groupes K-Means")]:
    a.scatter(P[:, 0], P[:, 1], c=c, cmap="coolwarm", s=12); a.set_title(titre)
sauver("fig_acp_kmeans")
print("Variance expliquée (2 axes) :", acp.explained_variance_ratio_.sum().round(3))
print("Indice de Rand ajusté :", round(adjusted_rand_score(y, groupes), 3))
print(pd.crosstab(y, groupes))
# %% Sélection de variables (dans le pipeline, sans fuite de données)
for nom, etape in [("30 variables", "passthrough"), ("10 meilleures", SelectKBest(f_classif, k=10)), ("ACP 10 axes", PCA(10, random_state=42))]:
    s = cross_val_score(make_pipeline(StandardScaler(), etape, SVC(C=10)), X, y, cv=cv, scoring=f2)
    print(f"{nom}: F2 = {s.mean():.3f} ± {s.std():.3f}")
