
import sys
import json
from pathlib import Path
import tensorflow as tf

from analisis_visual import evaluar

# =====================================
# CONFIGURACION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

# =====================================
# CARGAR MODELOS
# =====================================

print("Cargando FruitScan AI...")

modelo_identificacion = tf.keras.models.load_model(
    BASE_DIR / "modelo_identificacion.keras", compile=False
)

modelo_estado = tf.keras.models.load_model(
    BASE_DIR / "modelo_estado.keras", compile=False
)

# =====================================
# CARGAR CLASES
# =====================================

with open(BASE_DIR / "clases_identificacion.json", "r", encoding="utf-8") as f:
    clases_identificacion = json.load(f)

with open(BASE_DIR / "clases_estado.json", "r", encoding="utf-8") as f:
    clases_estado = json.load(f)


extractor = tf.keras.Model(modelo_identificacion.inputs[0],
                           modelo_identificacion.get_layer("global_average_pooling2d").output)


def analizar_fruta(ruta, mostrar=True):
    resultado = evaluar(ruta, lambda x: modelo_identificacion(x, training=False),
                        clases_identificacion, lambda x: modelo_estado(x, training=False),
                        clases_estado, lambda x: extractor(x, training=False))
    if mostrar:
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return resultado


if __name__ == "__main__":

    if len(sys.argv) > 1:
        ruta_imagen = " ".join(sys.argv[1:])
    else:
        ruta_imagen = "imagen_prueba.jpg"

    try:
        analizar_fruta(ruta_imagen)

    except Exception as error:
        print("\nError:", error)
