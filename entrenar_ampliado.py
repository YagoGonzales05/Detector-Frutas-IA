"""Ejecutar desde esta carpeta. Dependencia adicional de entrenamiento: scikit-learn."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.linear_model import LogisticRegression

BASE = Path(__file__).resolve().parent
DATOS = BASE / "muestra_fruits360"
with (DATOS / "etiquetas.json").open(encoding="utf-8") as archivo:
    etiquetas = json.load(archivo)
# Fotos propias: Training/NOMBRE para aprender, Test/NOMBRE para evaluar.
for split in ("Training", "Test"):
    for archivo in sorted((BASE / "mis_frutas" / split).glob("*/*")):
        if archivo.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            etiquetas[str(archivo.resolve())] = archivo.parent.name
clases = sorted(set(etiquetas.values()))
modelo = tf.keras.models.load_model(BASE / "modelo_identificacion.keras", compile=False)
extractor = tf.keras.Model(modelo.inputs[0], modelo.get_layer("global_average_pooling2d").output)

def extraer(grupo):
    rutas = [p for p in etiquetas if p.startswith(grupo + "/") or (Path(p).is_absolute() and Path(p).parent.parent.name == grupo)]
    vectores = []
    for inicio in range(0, len(rutas), 32):
        imagenes = []
        for ruta in rutas[inicio:inicio + 32]:
            with Image.open(DATOS / ruta) as img:
                imagenes.append(np.asarray(img.convert("RGB").resize((100, 100), Image.Resampling.NEAREST)))
        lote = tf.keras.applications.mobilenet_v2.preprocess_input(np.array(imagenes, dtype=np.float32))
        vectores.append(extractor(lote, training=False).numpy())
    return np.concatenate(vectores), np.array([clases.index(etiquetas[p]) for p in rutas])

x, y = extraer("Training")
if set(y) != set(range(len(clases))):
    raise ValueError("Cada fruta de prueba necesita ejemplos en mis_frutas/Training con el mismo nombre.")
cabeza = LogisticRegression(max_iter=500, class_weight="balanced", random_state=32).fit(x, y)
salida = tf.keras.layers.Dense(len(clases), activation="softmax", name="tipo_de_fruta")
ampliado = tf.keras.Model(extractor.input, salida(extractor.output))
salida.set_weights([cabeza.coef_.T, cabeza.intercept_])
x_test, y_test = extraer("Test")
aciertos = int((np.argmax(salida(x_test).numpy(), axis=1) == y_test).sum())
print(f"{len(clases)} clases, {len(y)} fotos de entrenamiento, {aciertos}/{len(y_test)} aciertos de prueba.", flush=True)
ampliado.save(BASE / "modelo_identificacion.keras")
(BASE / "clases_identificacion.json").write_text(json.dumps(dict(zip(clases, range(len(clases)))), ensure_ascii=False, indent=2), encoding="utf-8")

# Mantener el filtro de catálogo alineado con los índices del nuevo identificador.
with np.load(BASE / "banco_catalogo.npz") as anterior:
    centro = anterior["centro"]
    negativos = anterior["negativos"]
referencias = x - centro
referencias /= np.maximum(np.linalg.norm(referencias, axis=1, keepdims=True), 1e-8)
np.savez_compressed(BASE / "banco_catalogo.npz", centro=centro, negativos=negativos,
                    vectores=referencias.astype(np.float16), etiquetas=y)
