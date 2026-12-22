"""Chatbot à mots-clés (réponses préparées, pas d'IA générative)."""
import re
import unicodedata

from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

from src.modele import classer, colonnes, expliquer, modele, predire, resultats_cv as tableau, test

nom_modele = tableau.iloc[0]["modele"]
y_vrai, y_pred = test["diagnosis"], classer(test[colonnes])
tn, fp, fn, tp = confusion_matrix(y_vrai, y_pred).ravel()

def norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")

def contient(texte, mot):
    """Mot entier si le mot-clé est court (cc, f1, roc) ; sinon début de mot (compar...)."""
    mot = mot.strip()
    fin = r"\b" if len(mot) <= 3 else ""
    return re.search(r"\b" + re.escape(mot) + fin, texte) is not None

def analyser_cas(n):
    if not 1 <= n <= len(test):
        return f"Choisissez un numéro de cas entre 1 et {len(test)}."
    ligne = test.iloc[[n - 1]]
    r, sv = predire(ligne).iloc[0], expliquer(ligne)
    top = sorted(zip(colonnes, sv.values), key=lambda x: -abs(x[1]))[:3]
    reel = "maligne" if ligne["diagnosis"].iloc[0] == 1 else "bénigne"
    txt = (f"**Cas n° {n}** : prédiction **{r['Prédiction']}** (probabilité maligne : "
           f"{r['Probabilité maligne (%)']} %). Diagnostic réel : **{reel}**.\n\n")
    return txt + "".join(f"- `{c}` : pousse vers {'maligne' if v > 0 else 'bénigne'}\n" for c, v in top)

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
 (["limite", "probleme", "faiblesse", "amelior"],
  "Limites : petit jeu de données (569 cas), une seule source, aucune validation clinique, et "
  f"{fn} tumeurs malignes manquées sur {fn + tp} dans le test. Pistes : plus de données, tests externes, "
  "seuil de décision ajusté, zone « à vérifier »."),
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
 (["cancer", "sein", "mammaire", "benigne", "maligne", "tumeur"],
  "Le cancer du sein est l'un des cancers les plus fréquents chez les femmes. Une tumeur **bénigne** n'est pas "
  "cancéreuse, une tumeur **maligne** l'est. Ici, le modèle classe une tumeur selon des mesures de cellules."),
 (["application", "app ", "streamlit", "csv", "utiliser"],
  "L'application Streamlit (`app.py`) propose un menu : accueil, prédiction, import CSV, chat et performances."),
 (["merci", "thanks", "choukran", "chokran"], "Avec plaisir !"),
]

def repondre(question):
    q = norm(question)
    m = re.search(r"(?:cas|patient)\D{0,12}(\d+)", q)
    if m:
        return analyser_cas(int(m.group(1)))
    if re.search(r"\b(ai[ -]?je|j'ai|suis[ -]je|mon|ma|mes)\b.*\b(cancer|tumeur|malade|diagnostic|boule)", q):
        return ("Je ne peux pas donner de diagnostic personnel : ce projet est académique. "
                "Pour toute inquiétude, consultez un médecin.")
    for mots, rep in SUJETS:
        if rep and any(contient(q, k) for k in mots):
            return rep
    return ("Je n'ai pas compris. Essayez : « résultats du modèle », « matrice de confusion », « variables », "
            "« limites » ou « analyse le cas 4 ».")
