"""Repite la evaluación de apariencia con las imágenes reservadas para el reajuste."""
import csv
from collections import Counter
from pathlib import Path

from fruitscan import analizar_fruta


def main():
    base = Path(__file__).resolve().parent
    conteo = Counter()
    with (base / "evaluacion_estado.csv").open(encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            resultado = analizar_fruta(base / fila["archivo"], mostrar=False)
            etiqueta = resultado.get("estado") or "Aviso"
            conteo[fila["origen"], fila["estado"], etiqueta] += 1
    for (origen, real, predicha), cantidad in sorted(conteo.items()):
        print(f"{origen}: {real} → {predicha}: {cantidad}")


if __name__ == "__main__":
    main()
