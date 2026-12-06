"""Ejecuta python evaluar_identificacion.py desde el entorno de FruitScan."""
from collections import Counter
import json
from pathlib import Path

from analisis_visual import admitir, leer_rgb
from fruitscan import clases_identificacion, modelo_identificacion, extractor

BASE = Path(__file__).resolve().parent


def evaluar_grupo(nombre, ejemplos):
    resultados = Counter()
    confusiones = Counter()
    for ruta, esperada in ejemplos:
        imagen = leer_rgb(ruta)
        etiqueta = admitir(imagen, lambda v: modelo_identificacion(v, training=False), clases_identificacion, lambda v: extractor(v, training=False))["fruta"]
        resultados["total"] += 1
        if etiqueta is None:
            resultados["inciertas"] += 1
        elif etiqueta == esperada:
            resultados["correctas"] += 1
        else:
            resultados["errores"] += 1
            confusiones[esperada, etiqueta] += 1
    if resultados["total"]:
        print(f"\n{nombre}: {resultados['total']} imágenes, {resultados['correctas']} correctas, "
              f"{resultados['errores']} equivocadas y {resultados['inciertas']} inciertas.")
        for (real, predicha), n in confusiones.most_common(8):
            print(f"  {real} → {predicha}: {n}")


if __name__ == "__main__":
    muestra = BASE / "muestra_fruits360"
    etiquetas = json.loads((muestra / "etiquetas.json").read_text(encoding="utf-8"))
    evaluar_grupo("Fruits-360", ((muestra / k, v) for k, v in etiquetas.items() if k.startswith("Test/")))
    propias = BASE / "mis_frutas" / "Test"
    evaluar_grupo("Fotos propias", ((p, p.parent.name) for p in propias.glob("*/*")
                                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}))
