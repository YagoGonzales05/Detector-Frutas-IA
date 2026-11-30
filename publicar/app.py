
from flask import Flask, render_template, request, jsonify

from fruitscan import analizar_fruta, clases_identificacion

app = Flask(__name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def archivo_permitido(nombre):
    return (
        "." in nombre
        and nombre.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/")
def inicio():
    return render_template("index.html", catalogo=sorted(clases_identificacion))


@app.route("/analizar", methods=["POST"])
def analizar():

    if "imagen" not in request.files:
        return jsonify({"error": "No se recibió ninguna imagen"}), 400

    archivo = request.files["imagen"]

    if archivo.filename == "":
        return jsonify({"error": "No seleccionaste una imagen"}), 400

    if not archivo_permitido(archivo.filename):
        return jsonify({"error": "Formato de imagen no permitido"}), 400

    try:
        resultado = analizar_fruta(archivo.stream, mostrar=False)
        return jsonify(resultado)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
