"""Genera una aplicación Flask de inferencia en publicar/ a partir de los modelos locales."""
import json
import shutil
from pathlib import Path

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "publicar"

RUNTIME = '''import json
from pathlib import Path
from threading import Lock

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).resolve().parent

def cargar(nombre):
    etiquetas = json.loads((BASE / f"clases_{nombre}.json").read_text(encoding="utf-8"))
    modelo = Interpreter(model_path=str(BASE / f"modelo_{nombre}.tflite"), num_threads=1)
    modelo.allocate_tensors()
    return modelo, etiquetas

identificador, clases_identificacion = cargar("identificacion")
evaluador, clases_estado = cargar("estado")
bloqueo = Lock()

def clasificar(modelo, etiquetas, entrada):
    modelo.set_tensor(modelo.get_input_details()[0]["index"], entrada)
    modelo.invoke()
    valores = modelo.get_tensor(modelo.get_output_details()[0]["index"])[0]
    indice = int(np.argmax(valores))
    nombre = next(nombre for nombre, i in etiquetas.items() if i == indice)
    return nombre, round(float(valores[indice]) * 100, 2)

def analizar_fruta(archivo, mostrar=False):
    try:
        with Image.open(archivo) as imagen:
            rgb = ImageOps.exif_transpose(imagen).convert("RGB")
            pixeles = np.asarray(rgb.resize((100, 100), Image.Resampling.NEAREST), dtype=np.float32)
    except (OSError, UnidentifiedImageError) as error:
        raise ValueError("No se pudo leer la imagen.") from error
    entrada = (pixeles / 127.5 - 1.0)[None, ...]
    with bloqueo:
        fruta, cf = clasificar(identificador, clases_identificacion, entrada)
        estado, ce = clasificar(evaluador, clases_estado, entrada)
    return dict(fruta=fruta, confianza_fruta=cf, estado=estado, confianza_estado=ce)
'''

def convertir(nombre):
    modelo = tf.keras.models.load_model(ROOT / f"modelo_{nombre}.keras", compile=False)
    @tf.function(input_signature=[tf.TensorSpec([1, 100, 100, 3], tf.float32)])
    def predecir(entrada):
        return modelo(entrada, training=False)
    funcion = convert_variables_to_constants_v2(predecir.get_concrete_function())
    conversor = tf.lite.TFLiteConverter.from_concrete_functions([funcion])
    (DEST / f"modelo_{nombre}.tflite").write_bytes(conversor.convert())

def main():
    DEST.mkdir(exist_ok=True)
    for nombre in ("identificacion", "estado"):
        convertir(nombre)
        shutil.copy2(ROOT / f"clases_{nombre}.json", DEST)
    for nombre in ("templates", "static"):
        shutil.copytree(ROOT / nombre, DEST / nombre, dirs_exist_ok=True)
    shutil.copy2(ROOT / "app.py", DEST)
    (DEST / "fruitscan.py").write_text(RUNTIME, encoding="utf-8")
    (DEST / ".python-version").write_text("3.12\n")
    (DEST / "requirements.txt").write_text("Flask==3.1.3\nai-edge-litert==2.4.1\nnumpy>=1.26,<3\nPillow\n")
    config = {"builds": [{"src":"app.py","use":"@vercel/python","config":{"includeFiles":"{templates/**,static/**,*.json,*.tflite}"}}], "routes":[{"src":"/(.*)","dest":"app.py"}]}
    (DEST / "vercel.json").write_text(json.dumps(config, indent=2))
    print("Listo: publica la carpeta publicar con Root Directory = publicar.")
if __name__ == "__main__":
    main()
