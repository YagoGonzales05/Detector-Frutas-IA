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
extractor = Interpreter(model_path=str(BASE / "extractor_catalogo.tflite"), num_threads=1)
extractor.allocate_tensors()
bloqueo = Lock()

from analisis_visual import evaluar


def predecir(modelo, entrada):
    with bloqueo:
        modelo.set_tensor(modelo.get_input_details()[0]["index"], entrada)
        modelo.invoke()
        return modelo.get_tensor(modelo.get_output_details()[0]["index"])[0]


def analizar_fruta(archivo, mostrar=False):
    return evaluar(archivo, lambda x: predecir(identificador, x), clases_identificacion,
                   lambda x: predecir(evaluador, x), clases_estado, lambda x: predecir(extractor, x))
