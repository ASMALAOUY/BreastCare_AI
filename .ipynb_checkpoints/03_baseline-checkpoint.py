# Étudiante B : modèle de référence
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from commun import charger, evaluer

X, y = charger("train.csv")
modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
print(evaluer(modele, X, y))
