import markdown
from flask import Flask, jsonify, render_template, request
from chat_logic import repondre, analyser_nouveau, colonnes, test

app = Flask(__name__)

@app.route("/")
def accueil():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    question = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not question:
        return jsonify(reponse="Veuillez écrire une question.")
    texte = repondre(question)
    return jsonify(reponse=markdown.markdown(texte, extensions=["tables"]))

@app.route("/nouveau")
def nouveau():
    # deux exemples pour remplir le formulaire automatiquement
    exemples = {"benin": test[test.diagnosis == 0].iloc[0][colonnes].to_dict(),
                "malin": test[test.diagnosis == 1].iloc[0][colonnes].to_dict()}
    return render_template("nouveau.html", colonnes=colonnes, exemples=exemples)

@app.route("/predire", methods=["POST"])
def predire():
    try:
        valeurs = request.get_json(silent=True) or {}
        return jsonify(analyser_nouveau(valeurs))
    except (ValueError, TypeError) as e:
        return jsonify(erreur=str(e)), 400

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)