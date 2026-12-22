# 🎗️ BreastCare AI

Classification académique de tumeurs mammaires (bénignes ou malignes) à partir de mesures cellulaires.

> **Avertissement :** projet pédagogique, sans validation clinique. Il ne remplace pas un diagnostic médical.

## Sommaire
- [Équipe et contributions](#équipe-et-contributions)
- [Fonctionnalités](#fonctionnalités)
- [Données et méthode](#données-et-méthode)
- [Résultats](#résultats)
- [Installation et lancement](#installation-et-lancement)
- [Structure du projet](#structure-du-projet)
- [Confidentialité et limites](#confidentialité-et-limites)

## Équipe et contributions

Répartition établie d'après l'historique Git de la branche `main` (16 au 22 décembre 2026).

| Membre | Rôle principal | Apports poussés |
|---|---|---|
| **ASMALAOUY** | Science des données, modélisation, chatbot | Base du projet et première application |
| **fatimaezzahraSahmad** (`fe045001-netizen`) | Application, structuration, tests | Version Streamlit modulaire et documentation |

### ASMALAOUY
- **16/12, `first commit` :** préparation des données, analyse exploratoire, modèle de référence, comparaison et optimisation des modèles, évaluation finale, explicabilité SHAP (`01` à `06`, `commun.py`, `optimisation.py`), jeux de données, figures, modèles entraînés et `app_avancee.py`.
- **21/12, `ajout de chatboot` :** logique du chatbot (`chat_logic.py`), application web Flask (`flask_app.py`, `templates/`) et mise à jour des notebooks.

### fatimaezzahraSahmad
- **22/12, `Ajout du lien vers la page nouveau cas` :** amélioration de la page d'accueil Flask et ajout du `.gitignore`.
- **22/12, `Ajout de l'application Streamlit, des modules et des tests` :** application `app.py`, modules `src/` (modèle, chatbot, rapport PDF), tests, configuration, dépendances et documentation. Ajout de `07_analyse.py`, de `stabilite.csv`, du seuil de décision et de nouvelles figures (ACP et K-Means, apprentissage, calibration, précision-rappel).

*Le dernier envoi réorganise aussi des fichiers existants dans `data/`, `models/`, `figures/` et `scripts/`. Certains sont des copies à l'identique, d'autres des versions modifiées. Le travail initial reste attribué à son autrice.*

## Fonctionnalités
- Saisie d'un cas et prédiction avec sa probabilité.
- Gestion des cas enregistrés.
- Import d'un fichier CSV.
- Rapport PDF et export CSV.
- Assistant conversationnel.
- Explications SHAP et page de performances.

## Données et méthode
**Breast Cancer Wisconsin (Diagnostic)**, UCI / Kaggle : 569 cas, 30 variables, 357 bénins et 212 malins.

1. Séparation stratifiée 80 % entraînement, 20 % test.
2. Comparaison de 6 modèles et d'un réseau de neurones (MLP).
3. Optimisation par `GridSearchCV` (score F2) et validation imbriquée.
4. Seuil de décision fixé à 0,38.
5. Analyses complémentaires : ACP, K-Means, sélection de variables, SHAP.

## Résultats
Modèle SVM, seuil 0,38, sur 114 cas de test :

| Indicateur | Valeur |
|---|---|
| Faux négatifs | 2 |
| Faux positifs | 1 |
| Rappel (recall) | 95,2 % |
| Précision | 97,6 % |

La règle du seuil a été fixée après un premier examen du jeu de test : ces résultats sont un peu optimistes.

## Installation et lancement
Sous Windows :

```bat
git clone https://github.com/ASMALAOUY/BreastCare_AI.git
cd BreastCare_AI
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

| Action | Commande |
|---|---|
| Application principale | `.venv\Scripts\python -m streamlit run app.py` |
| Première version Streamlit | `.venv\Scripts\python -m streamlit run app_avancee.py` |
| Tests | `.venv\Scripts\python -m pytest` |

Pour la version Flask :

```bat
.venv\Scripts\python -m pip install flask markdown
.venv\Scripts\python -m flask --app flask_app run
```

## Structure du projet
```
BreastCare_AI/
├── app.py              Application Streamlit principale
├── src/                Modèle, chatbot, rapport PDF
├── scripts/            Étapes d'analyse 01 à 07
├── tests/              Tests automatiques
├── data/               Jeux de données et résultats
├── models/             Modèles entraînés et seuil
├── figures/            Graphiques
├── flask_app.py        Application web Flask
├── chat_logic.py       Chatbot de la version Flask
├── templates/          Pages HTML
├── app_avancee.py      Première version Streamlit
└── BreastCare.ipynb    Notebook du projet
```

Les autres fichiers à la racine appartiennent à la première version et sont conservés.

## Confidentialité et limites
- Ne saisissez aucun nom de patient réel. Les cas sont enregistrés localement dans `data/mes_cas.csv`, à ne pas publier.
- Petit jeu de données issu d'une seule source.
- Aucune validation clinique.
