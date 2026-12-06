"""Evalúa fotos etiquetadas con el flujo real de la aplicación."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def evaluar(fichero, raiz, analizar):
    conteo = Counter()
    estados = Counter()
    with fichero.open(encoding="utf-8-sig", newline="") as entrada:
        lector = csv.DictReader(entrada)
        if not {"archivo", "fruta", "estado"}.issubset(lector.fieldnames or []):
            raise ValueError("El CSV necesita las columnas archivo,fruta,estado.")
        for fila in lector:
            ruta = raiz / fila["archivo"]
            real = fila["fruta"].strip()
            estado_real = fila["estado"].strip().replace("Recién", "Recien")
            if estado_real and estado_real not in {"Recien", "Leve", "Podrido"}:
                raise ValueError(f"Estado desconocido en {ruta}: {estado_real}")
            pred = analizar(ruta, mostrar=False)
            fruta, estado = pred["fruta"], pred["estado"]
            if real == "Fuera":
                conteo["Entradas fuera del catálogo"] += 1
                conteo["Rechazos correctos"] += fruta is None and estado is None
                continue
            if real:
                conteo["Frutas con identidad anotada"] += 1
                conteo["Identificaciones correctas"] += fruta == real
                conteo["Avisos para frutas del catálogo"] += fruta is None
                conteo["Identificaciones equivocadas"] += fruta is not None and fruta != real
            if estado_real:
                estados[estado_real, estado or "Aviso"] += 1
            if real and estado_real:
                conteo["Fotos con tipo y estado anotados"] += 1
                conteo["Tipo y estado correctos en la misma foto"] += fruta == real and estado == estado_real
    return conteo, estados


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--raiz", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    from fruitscan import analizar_fruta
    conteo, estados = evaluar(args.csv, args.raiz, analizar_fruta)
    for etiqueta, n in conteo.items():
        print(f"{etiqueta}: {n}")
    for (real, predicha), n in sorted(estados.items()):
        print(f"{real} → {predicha}: {n}")
