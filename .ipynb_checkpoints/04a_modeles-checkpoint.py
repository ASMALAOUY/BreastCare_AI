# Étudiante A
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from optimisation import optimiser

def pipe(m):
    return Pipeline([("scaler", StandardScaler()), ("m", m)])

optimiser({
    "Regression logistique": (pipe(LogisticRegression(max_iter=5000)),
        {"m__C": [0.01, 0.1, 1, 10, 100]}),
    "KNN": (pipe(KNeighborsClassifier()),
        {"m__n_neighbors": [3, 5, 7, 9, 11, 15], "m__weights": ["uniform", "distance"]}),
    "SVM": (pipe(SVC(probability=True, random_state=42)),
        {"m__C": [0.1, 1, 10, 100], "m__gamma": ["scale", 0.01, 0.001], "m__kernel": ["rbf", "linear"]}),
}, "A")
