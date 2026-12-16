# Étudiante B
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from optimisation import optimiser

optimiser({
    "Arbre de decision": (DecisionTreeClassifier(random_state=42),
        {"max_depth": [3, 4, 5, 7, None], "min_samples_leaf": [1, 3, 5, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
        {"n_estimators": [100, 300], "max_depth": [5, 10, None]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42),
        {"learning_rate": [0.05, 0.1], "n_estimators": [100, 200], "max_depth": [2, 3]}),
}, "B")
