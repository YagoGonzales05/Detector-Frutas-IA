"""Genera una aplicación Flask de inferencia en publicar/ a partir de los modelos locales."""
import json
import shutil
from pathlib import Path

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "publicar"

def convertir(nombre, salida=None):
    modelo = tf.keras.models.load_model(ROOT / f"modelo_{nombre}.keras", compile=False)
    if salida:
        modelo = tf.keras.Model(modelo.inputs[0], modelo.get_layer("global_average_pooling2d").output)
    @tf.function(input_signature=[tf.TensorSpec([1, 100, 100, 3], tf.float32)])
    def predecir(entrada):
        return modelo(entrada, training=False)
    funcion = convert_variables_to_constants_v2(predecir.get_concrete_function())
    conversor = tf.lite.TFLiteConverter.from_concrete_functions([funcion])
    (DEST / (salida or f"modelo_{nombre}.tflite")).write_bytes(conversor.convert())

def main():
    DEST.mkdir(exist_ok=True)
    for nombre in ("identificacion", "estado"):
        convertir(nombre)
        shutil.copy2(ROOT / f"clases_{nombre}.json", DEST)
    convertir("identificacion", "extractor_catalogo.tflite")
    for nombre in ("templates", "static"):
        shutil.copytree(ROOT / nombre, DEST / nombre, dirs_exist_ok=True)
    shutil.copy2(ROOT / "app.py", DEST)
    shutil.copy2(ROOT / "fruitscan_lite.py", DEST / "fruitscan.py")
    for archivo in ("analisis_visual.py", "forma_color.py", "referencias_forma.npz", "admision.py", "banco_catalogo.npz", "textura_foto.py", "textura_foto.npz"):
        shutil.copy2(ROOT / archivo, DEST)
    (DEST / ".python-version").write_text("3.12\n")
    (DEST / "requirements.txt").write_text("Flask==3.1.3\nai-edge-litert==2.4.1\nnumpy>=1.26,<3\nPillow\n")
    config = {"builds": [{"src":"app.py","use":"@vercel/python","config":{"includeFiles":"{templates/**,static/**,*.json,*.tflite,*.npz}"}}], "routes":[{"src":"/(.*)","dest":"app.py"}]}
    (DEST / "vercel.json").write_text(json.dumps(config, indent=2))
    print("Listo: publica la carpeta publicar con Root Directory = publicar.")
if __name__ == "__main__":
    main()
