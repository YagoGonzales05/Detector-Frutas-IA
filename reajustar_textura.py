"""Reproduce la regresión logística que filtra ilustraciones antes de la identificación."""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    base = Path(__file__).resolve().parent
    with np.load(base / "muestras_textura.npz") as datos:
        x, y = datos["x"], datos["y"]
    escala = StandardScaler().fit(x)
    modelo = LogisticRegression(C=.3, class_weight={0: 3, 1: 1}, random_state=14, max_iter=500)
    modelo.fit(escala.transform(x), y)
    coef = modelo.coef_[0] / escala.scale_
    sesgo = modelo.intercept_[0] - escala.mean_ @ coef
    destino = base / "textura_reajustada.npz"
    np.savez(destino, coef=coef, sesgo=sesgo)
    print(f"Coeficientes guardados en {destino}")


if __name__ == "__main__":
    main()
