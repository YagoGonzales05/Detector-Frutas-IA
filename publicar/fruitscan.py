import json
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
