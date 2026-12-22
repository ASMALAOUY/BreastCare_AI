"""BreastCare AI - lancer avec : streamlit run app.py"""
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)

from src.chatbot import repondre
from src.modele import (DATA, RACINE, SEUIL, classer, colonnes, expliquer, modele, predire,
                        resultats_cv, test, train, valider)
from src.rapport import creer_pdf

st.set_page_config(page_title="BreastCare AI", page_icon="🎗️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;700;800&display=swap');
h1,h2,h3,[data-testid="stMetricValue"]{font-family:'Outfit',sans-serif!important}
[data-testid="stAppViewContainer"]{background:radial-gradient(circle at 90% 0%,#ffe0ec 0,transparent 38%),#fffafb}
[data-testid="stSidebar"]{background:#3b0d2c}
[data-testid="stSidebar"] a span,[data-testid="stSidebar"] a p{color:#ffeaf2!important}
[data-testid="stSidebar"] a{border-radius:12px;padding:8px 12px}
[data-testid="stSidebar"] a:hover,[data-testid="stSidebar"] a[aria-current="page"]{background:#a61e4d!important}
[data-testid="stSidebar"] [data-testid="stAlert"] p{color:#4a1d00!important;font-weight:600}
[data-testid="stMetric"]{background:#fff;border-radius:20px;padding:20px 24px;border-left:6px solid #e64980;box-shadow:0 10px 30px #a61e4d1a}
.hero{position:relative;overflow:hidden;color:#fff;border-radius:28px;padding:48px 40px;margin-bottom:24px;background:linear-gradient(115deg,#3b0d2c,#a61e4d 60%,#f06595)}
.hero::after{content:"";position:absolute;right:-30px;top:-50px;width:340px;height:300px;background:radial-gradient(circle at 30% 35%,#fff6 0 18px,#ffffff24 19px 70px,transparent 71px),radial-gradient(circle at 70% 55%,#fff5 0 26px,#ffffff1f 27px 95px,transparent 96px),radial-gradient(circle at 35% 80%,#fff5 0 10px,#ffffff24 11px 42px,transparent 43px)}
.hero h1{color:#fff;margin:0;padding:0 0 8px;font-size:3rem;font-weight:800}
.hero div{font-size:1.1rem;max-width:640px}
[class*="st-key-action"]{background:#fff;border:1px solid #f7c6d9;border-radius:22px;padding:24px;transition:transform .2s,box-shadow .2s}
[class*="st-key-action"]:hover{transform:translateY(-4px);box-shadow:0 16px 34px #a61e4d2e}
[class*="st-key-action"] a{background:#a61e4d;border-radius:30px;padding:8px 18px;justify-content:center}
[class*="st-key-action"] a p,[class*="st-key-action"] a span{color:#fff!important}
.stButton button,.stDownloadButton button{border-radius:30px;font-weight:600}
@media (prefers-reduced-motion:reduce){[class*="st-key-action"]{transition:none}}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:340px;max-width:340px}
[data-testid="stSidebar"] a span,[data-testid="stSidebar"] a p{font-size:1.15rem}
[data-testid="stSidebar"] a{padding:12px 16px}
</style>""", unsafe_allow_html=True)

MESURES = {"radius": "Rayon", "texture": "Texture", "perimeter": "Périmètre", "area": "Surface",
           "smoothness": "Régularité", "compactness": "Compacité", "concavity": "Concavité",
           "concave points": "Points concaves", "symmetry": "Symétrie", "fractal_dimension": "Dimension fractale"}
STATS = {"mean": "Moyenne", "se": "Erreur standard", "worst": "Pire valeur"}
FICHIER = DATA / "mes_cas.csv"

def entete(titre, texte):
    st.markdown(f'<div class="hero"><h1>{titre}</h1><div>{texte}</div></div>', unsafe_allow_html=True)

def mes_cas():
    if "cas" not in st.session_state:
        st.session_state.cas = (pd.read_csv(FICHIER, dtype={"nom": str}) if FICHIER.exists()
                                else pd.DataFrame(columns=["nom", *colonnes]))
    return st.session_state.cas

def enregistrer(df):
    st.session_state.cas = df.reset_index(drop=True)
    st.session_state.cas.to_csv(FICHIER, index=False)

def resultat(cas):
    r = predire(cas).iloc[0]
    p = r["Probabilité maligne (%)"]
    a, b, c = st.columns(3)
    a.metric("Prédiction", r["Prédiction"])
    b.metric("Probabilité maligne", f"{p} %")
    c.metric("Seuil de décision", f"{SEUIL:.0%}")
    st.progress(min(int(p), 100))
    if SEUIL * 50 <= p <= 70:
        st.warning("Zone d'incertitude : ce cas est à vérifier.")
    X = valider(cas)
    hors = [c for c in colonnes if not train[c].min() <= X[c].iloc[0] <= train[c].max()]
    if hors:
        st.warning(f"Valeurs hors des données d'entraînement, résultat peu fiable : {', '.join(hors[:6])}")
    with st.expander("Pourquoi ce résultat ? (SHAP)"):
        if st.toggle("Calculer l'explication"):
            shap.plots.waterfall(expliquer(cas), max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)

def accueil():
    entete("🎗️ BreastCare AI", "Aide à la classification des tumeurs mammaires, projet de machine learning.")
    a, b, c = st.columns(3)
    a.metric("Cas étudiés", len(train) + len(test))
    b.metric("Variables", len(colonnes))
    c.metric("Recall sur le test", f"{recall_score(test['diagnosis'], classer(test[colonnes])):.1%}")
    st.subheader("Que voulez-vous faire ?")
    actions = [(1, "Saisir un cas", "✍️", "Entrez les 30 mesures et obtenez la prédiction avec son explication."),
               (2, "Mes cas", "🗂️", "Retrouvez, modifiez et exportez les cas enregistrés."),
               (3, "Importer un fichier CSV", "📁", "Analysez plusieurs cas en une seule fois.")]
    for colonne, (page, texte, icone, detail) in zip(st.columns(3), actions):
        with colonne, st.container(key=f"action_{page}"):
            st.markdown(f"### {icone} {texte}")
            st.write(detail)
            st.page_link(PAGES[page], label="Ouvrir")

def saisie():
    entete("✍️ Saisir un cas", "Écrivez vos 30 mesures dans le tableau, ou partez d'un exemple.")
    a, b = st.columns(2)
    nom = a.text_input("Nom du cas", "Mon cas")
    depart = b.selectbox("Point de départ", [None, *range(len(test))],
                         format_func=lambda k: "Tableau vide" if k is None else f"Exemple n° {k + 1}")
    grille = pd.DataFrame({t: [None if depart is None else float(test.loc[depart, f"{m}_{s}"]) for m in MESURES]
                           for s, t in STATS.items()}, index=list(MESURES.values()), dtype=float)
    saisi = st.data_editor(grille, key=f"grille_{depart}", width="stretch", height=390,
                           column_config={t: st.column_config.NumberColumn(min_value=0.0, format="%.5f")
                                          for t in STATS.values()})
    cas = pd.DataFrame([{f"{m}_{s}": saisi.loc[fr, t] for m, fr in MESURES.items() for s, t in STATS.items()}])
    if cas.isna().any().any():
        st.info(f"Il reste {int(cas.isna().sum().sum())} valeur(s) à remplir.")
        return
    resultat(cas)
    if st.button("➕ Ajouter à mes cas", type="primary"):
        if not nom.strip():
            st.error("Donnez un nom au cas.")
        else:
            enregistrer(pd.concat([mes_cas(), cas.assign(nom=nom.strip())])[["nom", *colonnes]])
            st.success("Cas ajouté.")

def gestion():
    entete("🗂️ Mes cas", "Ajoutez, modifiez ou supprimez des lignes, puis enregistrez.")
    st.caption("Les cas sont enregistrés dans data/mes_cas.csv. Ne saisissez aucun nom de patient réel. "
               "Ils ne servent pas à entraîner le modèle.")
    df = st.data_editor(mes_cas(), num_rows="dynamic", hide_index=True, key="editeur",
                        column_config={"nom": st.column_config.TextColumn("Nom", required=True),
                                       **{c: st.column_config.NumberColumn(min_value=0.0, format="%.5f") for c in colonnes}})
    if st.button("💾 Enregistrer les modifications"):
        enregistrer(df)
        del st.session_state["editeur"]
        st.rerun()
    if df.empty:
        st.info("Aucun cas. Ajoutez une ligne ici ou utilisez la page « Saisir un cas ».")
        return
    try:
        res = predire(df)
    except ValueError as e:
        st.error(f"Complétez toutes les cases. {e}")
        return
    st.subheader("Résultats")
    st.dataframe(res.assign(Nom=df["nom"])[["Nom", *res.columns]], hide_index=True)
    telechargements(res)

def telechargements(res):
    a, b = st.columns(2)
    a.download_button("Résultats (CSV)", res.to_csv(index=False), "resultats.csv")
    b.download_button("Rapport (PDF)", creer_pdf(res), "rapport.pdf", "application/pdf")

def import_csv():
    entete("📁 Importer un fichier", "Analysez jusqu'à 500 cas en une fois.")
    st.download_button("Télécharger un exemple", test[colonnes].head(10).to_csv(index=False), "exemple.csv")
    fichier = st.file_uploader("CSV contenant les 30 variables", type="csv")
    if not fichier:
        return
    try:
        df = pd.read_csv(fichier)
        if len(df) > 500:
            raise ValueError("Le fichier dépasse 500 lignes.")
        res = predire(df)
    except ValueError as e:
        st.error(str(e))
        return
    st.dataframe(res)
    telechargements(res)
    if st.button("➕ Ajouter ces cas à mes cas"):
        noms = [f"Import {i + 1}" for i in range(len(df))]
        enregistrer(pd.concat([mes_cas(), valider(df).assign(nom=noms)])[["nom", *colonnes]])
        st.success("Cas ajoutés.")

def chat():
    entete("💬 Assistant", "Réponses préparées sur le projet (pas d'IA générative).")
    messages = st.session_state.setdefault("messages", [
        ("assistant", "Bonjour ! Posez une question, ou écrivez « analyse le cas 4 ».")])
    question = st.chat_input("Votre question...")
    if question:
        messages += [("user", question), ("assistant", repondre(question))]
    for role, texte in messages:
        st.chat_message(role).markdown(texte)

def performances():
    entete("📊 Performances", f"Évaluation sur {len(test)} cas de test, seuil {SEUIL:.0%}.")
    y, p = test["diagnosis"], classer(test[colonnes])
    mesures = {"Accuracy": accuracy_score(y, p), "Precision": precision_score(y, p), "Recall": recall_score(y, p),
               "F2": fbeta_score(y, p, beta=2), "ROC-AUC": roc_auc_score(y, modele.predict_proba(test[colonnes])[:, 1])}
    for zone, (nom, v) in zip(st.columns(5), mesures.items()):
        zone.metric(nom, f"{v:.1%}")
    t1, t2, t3, t4 = st.tabs(["Modèles", "Évaluation", "Données", "Non supervisé"])
    with t1:
        st.dataframe(resultats_cv, hide_index=True)
        st.dataframe(pd.read_csv(DATA / "stabilite.csv"), hide_index=True)
    with t2:
        fig, ax = plt.subplots(figsize=(4, 3))
        ConfusionMatrixDisplay.from_predictions(y, p, display_labels=["B", "M"], ax=ax)
        st.pyplot(fig, clear_figure=True, width="content")
    for onglet, noms in [(t2, ["roc", "precision_recall", "calibration", "apprentissage", "shap"]),
                         (t3, ["classes", "correlation", "hist", "box"]), (t4, ["acp_kmeans"])]:
        with onglet:
            for n in noms:
                st.image(str(RACINE / "figures" / f"fig_{n}.png"), caption=n.replace("_", " ").capitalize())

PAGES = [st.Page(accueil, title="Accueil", icon="🏠", default=True),
         st.Page(saisie, title="Saisir un cas", icon="✍️"),
         st.Page(gestion, title="Mes cas", icon="🗂️"),
         st.Page(import_csv, title="Fichier CSV", icon="📁"),
         st.Page(chat, title="Assistant", icon="💬"),
         st.Page(performances, title="Performances", icon="📊")]
page = st.navigation(PAGES)
st.sidebar.warning("Projet académique : ne remplace pas un diagnostic médical.")
page.run()
