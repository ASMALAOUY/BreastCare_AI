# Fonction d'optimisation partagée
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from commun import charger, evaluer, cv, f2

def optimiser(modeles, suffixe):
    X, y = charger("data/train.csv")
    lignes, meilleurs = [], {}
    for nom, (modele, grille) in modeles.items():
        recherche = GridSearchCV(modele, grille, cv=cv, scoring=f2, n_jobs=-1)
        recherche.fit(X, y)
        meilleurs[nom] = recherche.best_estimator_
        lignes.append({"modele": nom, **evaluer(recherche.best_estimator_, X, y)})
        print(nom, recherche.best_params_)
    resultats = pd.DataFrame(lignes)
    print(resultats.to_string(index=False))
    resultats.to_csv(f"data/resultats_{suffixe}.csv", index=False)
    joblib.dump(meilleurs, f"models/modeles_{suffixe}.joblib")
