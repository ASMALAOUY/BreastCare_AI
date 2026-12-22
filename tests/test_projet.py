import pytest

from src.chatbot import repondre
from src.modele import predire, test
from src.rapport import creer_pdf

def test_accuracy_ne_dit_pas_bonjour():
    assert "accuracy" in repondre("Quelle est l'accuracy ?")
    assert repondre("cc").startswith("Bonjour")

def test_prediction_et_pdf():
    res = predire(test.head(3))
    assert len(res) == 3
    assert creer_pdf(res).startswith(b"%PDF")

@pytest.mark.parametrize("valeur", [-1, None, "abc"])
def test_valeurs_invalides(valeur):
    df = test.head(1).astype(object)
    df.iloc[0, 0] = valeur
    with pytest.raises(ValueError):
        predire(df)

def test_limites_et_question_personnelle():
    assert repondre("Quelles sont les limites du modèle ?").startswith("Limites")
    assert "médecin" in repondre("Est-ce que j'ai le cancer ?")

def test_colonnes_manquantes():
    with pytest.raises(ValueError, match="manquantes"):
        predire(test.drop(columns="radius_mean"))

@pytest.mark.parametrize("page", ["accueil", "saisie", "gestion", "import_csv", "chat", "performances"])
def test_pages(page):
    from streamlit.testing.v1 import AppTest
    code = open("app.py", encoding="utf-8").read().split("page = st.navigation")[0]
    # page_link exige la navigation : on le neutralise pour tester chaque page seule
    at = AppTest.from_string(code + f"st.page_link = lambda *a, **k: None\n{page}()", default_timeout=60).run()
    assert not at.exception
