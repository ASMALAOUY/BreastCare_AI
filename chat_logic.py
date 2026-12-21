# Logique du chatbot : utilisée par flask_app.py
import re
import unicodedata

import joblib
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

modele = joblib.load("model.joblib")
train, test = pd.read_csv("train.csv"), pd.read_csv("test.csv")
colonnes = list(modele.feature_names_in_)

def _proba(X):
    return modele.predict_proba(pd.DataFrame(X, columns=colonnes))[:, 1]

explainer = shap.Explainer(_proba, shap.sample(train[colonnes], 100, random_state=42))
tableau = pd.concat([pd.read_csv("resultats_A.csv"), pd.read_csv("resultats_B.csv")]).sort_values("f2", ascending=False)
nom_modele = tableau.iloc[0]["modele"]
y_vrai, y_pred = test["diagnosis"], modele.predict(test[colonnes])
tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred).ravel()

def norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")

def analyser_cas(n):
    if not 1 <= n <= len(test):
        return f"Le jeu de test contient {len(test)} cas : choisissez un numéro entre 1 et {len(test)}."
    ligne = test.iloc[[n - 1]][colonnes]
    p = float(modele.predict_proba(ligne)[0, 1])
    sv = explainer(ligne)[0]
    top = sorted(zip(colonnes, sv.values), key=lambda x: -abs(x[1]))[:3]
    reel = "maligne" if test.iloc[n - 1]["diagnosis"] == 1 else "bénigne"
    verdict = "Maligne" if modele.predict(ligne)[0] == 1 else "Bénigne"
    txt = (f"**Cas n° {n}** : le modèle prédit **{verdict}** (probabilité maligne : {p:.1%}). "
           f"Le diagnostic réel de ce cas est **{reel}**.\n\nVariables les plus influentes :\n")
    for c, v in top:
        txt += f"- `{c}` : {'pousse vers maligne' if v > 0 else 'pousse vers bénigne'}\n"
    if 0.3 <= p <= 0.7:
        txt += "\n⚠️ Probabilité proche de 50 % : le modèle hésite, ce cas serait à vérifier."
    return txt

SUJETS = [
 (["bonjour", "salut", "salam", "hello", "slm", "cc"],
  "Bonjour ! Je peux vous expliquer le projet BreastCare AI, ses données, ses modèles et ses résultats."),
 (["cas ", "patient"], None),
 (["confusion", "faux negatif", "erreur"],
  f"Sur {len(test)} cas de test : {tn} bénignes bien classées, {tp} malignes bien classées, "
  f"**{fn} malignes classées bénignes** (l'erreur la plus grave) et {fp} bénignes classées malignes."),
 (["resultat", "performance", "recall", "rappel", "precision", "accuracy", "f1", "roc", "metrique", "score"],
  f"Modèle **{nom_modele}** sur le test : accuracy {accuracy_score(y_vrai, y_pred):.1%}, "
  f"precision {precision_score(y_vrai, y_pred):.1%}, recall {recall_score(y_vrai, y_pred):.1%}.\n\n"
  "- **Accuracy** : part des réponses justes.\n- **Precision** : quand il dit « maligne », a-t-il raison ?\n"
  "- **Recall** : combien de tumeurs malignes sont trouvées ?\n- **F1** : compromis entre precision et recall.\n"
  "- **ROC-AUC** : capacité à séparer les deux classes."),
 (["compar", "meilleur", "algorithme", "modele", "svm", "knn", "foret", "arbre", "boosting", "logistique"],
  f"Nous avons comparé 6 algorithmes (régression logistique, KNN, arbre de décision, Random Forest, SVM, "
  f"Gradient Boosting). Le meilleur selon le F2-score en validation croisée est **{nom_modele}**.\n\n"
  + tableau[["modele", "recall", "precision", "f2"]].to_markdown(index=False)),
 (["variable", "mean", "worst", "feature", "colonne", "mesure", "rayon", "texture", "concav"],
  "Le jeu de données a **30 variables** : 10 caractéristiques des noyaux cellulaires (rayon, texture, périmètre, "
  "surface, régularité, compacité, concavité, points concaves, symétrie, dimension fractale), chacune résumée "
  "par `_mean` (moyenne), `_se` (erreur standard) et `_worst` (moyenne des 3 plus grandes valeurs)."),
 (["donnee", "dataset", "jeu de", "wisconsin", "kaggle", "569"],
  "Dataset **Breast Cancer Wisconsin (Diagnostic)** : 569 cas, 30 variables numériques, 357 bénignes (B) et "
  "212 malignes (M). Nous gardons 80 % pour l'entraînement et 20 % pour le test."),
 (["shap", "explic", "interpret", "pourquoi"],
  "SHAP mesure l'influence de chaque variable sur une prédiction : rouge = pousse vers maligne, bleu = vers "
  "bénigne. Dites par exemple « analyse le cas 4 » et je vous donne les variables les plus influentes."),
 (["limite", "probleme", "faiblesse", "amelior"],
  "Limites : petit jeu de données (569 cas), une seule source, aucune validation clinique, et "
  f"{fn} tumeurs malignes manquées sur {fn + tp} dans le test. Pistes : plus de données, tests externes, "
  "seuil de décision ajusté, zone « à vérifier »."),
 (["cancer", "sein", "mammaire", "benigne", "maligne", "tumeur"],
  "Le cancer du sein est l'un des cancers les plus fréquents chez les femmes. Une tumeur **bénigne** n'est pas "
  "cancéreuse, une tumeur **maligne** l'est. Ici, le modèle classe une tumeur selon des mesures de cellules."),
 (["application", "app ", "streamlit", "csv", "utiliser"],
  "L'application Streamlit (`app_avancee.py`) a 4 onglets : analyse d'un cas, import CSV, données, performances."),
 (["merci", "thanks", "choukran", "chokran"], "Avec plaisir !"),
]

def repondre(question):
    q = norm(question)
    m = re.search(r"(?:cas|patient)\D{0,12}(\d+)", q)
    if m:
        return analyser_cas(int(m.group(1)))
    if any(k in q for k in ["ai-je", "j'ai un cancer", "suis-je malade", "diagnostic personnel", "mon cancer"]):
        return ("Je ne peux pas donner de diagnostic personnel : ce projet est académique. "
                "Pour toute inquiétude, consultez un médecin.")
    for mots, rep in SUJETS:
        if rep and any(k in q for k in mots):
            return rep
    return ("Je n'ai pas compris. Essayez : « résultats du modèle », « matrice de confusion », « variables », "
            "« limites » ou « analyse le cas 4 ».")
def analyser_nouveau(valeurs):
    """valeurs : dict {nom_variable: nombre}. Retourne un dict avec le résultat."""
    manquantes = [c for c in colonnes if c not in valeurs]
    if manquantes:
        raise ValueError(f"Variables manquantes : {manquantes[:3]}...")
    ligne = pd.DataFrame([{c: float(valeurs[c]) for c in colonnes}])[colonnes]
    if (ligne < 0).any().any():
        raise ValueError("Les mesures ne peuvent pas être négatives.")
    p = float(modele.predict_proba(ligne)[0, 1])
    sv = explainer(ligne)[0]
    top = sorted(zip(colonnes, sv.values), key=lambda x: -abs(x[1]))[:3]
    return {
        "prediction": "Maligne" if modele.predict(ligne)[0] == 1 else "Bénigne",
        "probabilite": round(p * 100, 1),
        "hesite": 0.3 <= p <= 0.7,
        "variables": [{"nom": c, "effet": "pousse vers maligne" if v > 0 else "pousse vers bénigne"}
                      for c, v in top],
    }