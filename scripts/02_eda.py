# Étudiante A : analyse exploratoire (sur train.csv uniquement)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/train.csv")
variables = [c for c in df.columns if c.endswith("_mean")]

# 1. Répartition des classes
sns.countplot(data=df, x="diagnosis")
plt.title("Classes (0 = bénigne, 1 = maligne)")
plt.savefig("figures/fig_classes.png", bbox_inches="tight"); plt.close()

# 2. Histogrammes et boxplots par classe
for type_graphe in ["hist", "box"]:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, var in zip(axes.flat, variables):
        if type_graphe == "hist":
            sns.histplot(data=df, x=var, hue="diagnosis", ax=ax)
        else:
            sns.boxplot(data=df, x="diagnosis", y=var, ax=ax)
    plt.tight_layout()
    plt.savefig(f"figures/fig_{type_graphe}.png"); plt.close()

# 3. Corrélations
plt.figure(figsize=(10, 8))
sns.heatmap(df[variables + ["diagnosis"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.savefig("figures/fig_correlation.png", bbox_inches="tight"); plt.close()

print(df.groupby("diagnosis")[variables].mean().T)
