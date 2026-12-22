# 🎗️ BreastCare AI
Classification académique de tumeurs mammaires. **Ne remplace pas un diagnostic médical.**

## Auteures et répartition du travail
- Étudiante A (nom à compléter) : analyse exploratoire, modèles (régression logistique, KNN, SVM), SHAP.
- Étudiante B (nom à compléter) : fonctions communes, modèles (à vérifier et compléter).

## Données
Breast Cancer Wisconsin (Diagnostic), UCI / Kaggle : 569 cas, 30 variables, 357 bénins, 212 malins.

## Méthode
Split stratifié 80/20, 6 modèles + MLP, GridSearchCV (F2), validation imbriquée, seuil 0,38, ACP, K-Means, sélection de variables, SHAP.

## Résultats (114 cas de test, SVM, seuil 0,38)
2 faux négatifs, 1 faux positif, recall 95,2 %, precision 97,6 %.
La règle du seuil a été fixée après un premier examen du test : résultat un peu optimiste.

## Application
Saisie d'un cas dans un tableau, gestion de ses cas, import CSV, rapport PDF, assistant, performances.

## Lancer (Windows)
    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-dev.txt
    .venv\Scripts\python -m streamlit run app.py
    .venv\Scripts\python -m pytest

Pour tout réentraîner : ouvrir `BreastCare.ipynb` et « Exécuter tout ».

## Limites
Petit jeu de données, une seule source, aucune validation clinique.
