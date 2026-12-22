# Étape commune : nettoyage et séparation des données (data.csv dans le même dossier)
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/data.csv")
df = df.drop(columns=["id", "Unnamed: 32"])          # identifiant + colonne vide
df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})

print("Dimensions :", df.shape)
print("Classes :", df["diagnosis"].value_counts().to_dict())
print("Valeurs manquantes :", df.isna().sum().sum())
print("Doublons :", df.duplicated().sum())

X = df.drop(columns="diagnosis")
y = df["diagnosis"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train.assign(diagnosis=y_train).to_csv("data/train.csv", index=False)
X_test.assign(diagnosis=y_test).to_csv("data/test.csv", index=False)
print("Train :", X_train.shape, "| Test :", X_test.shape)
