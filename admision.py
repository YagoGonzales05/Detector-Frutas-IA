"""Admisión de fotografías por textura y proximidad al catálogo."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from textura_foto import parece_grafico as aspecto_grafico

@lru_cache(maxsize=1)
def banco():
    with np.load(Path(__file__).with_name("banco_catalogo.npz")) as f:
        return f["centro"], f["vectores"].astype(np.float32), f["etiquetas"], f["negativos"].astype(np.float32)


def compatible(vectores, clase):
    centro, referencias, etiquetas, negativos = banco()
    x = np.asarray(vectores).reshape(-1, len(centro)) - centro
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    similitudes = x @ referencias.T
    misma = similitudes[:, etiquetas == clase]
    if misma.shape[1] == 0:
        return False
    apoyo = misma.max(axis=1)
    ajeno = (x @ negativos.T).max(axis=1)
        if np.any((ajeno > .55) & (ajeno > apoyo + .025)):
        return False
    return bool(np.any((apoyo >= .46) & (apoyo >= similitudes.max(axis=1) - .14)))
def consenso_catalogo(vectores, similitud_minima=.78, margen_minimo=.075):
    """Rescata una identificación si dos vistas se parecen claramente a la misma fruta."""
    centro, referencias, etiquetas, negativos = banco()
    x = np.asarray(vectores).reshape(-1, len(centro)) - centro
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    similitudes = x @ referencias.T
    ganadores = etiquetas[similitudes.argmax(axis=1)]
    if len(np.unique(ganadores)) != 1:
        return None
    clase = int(ganadores[0])
    mejor = similitudes.max(axis=1)
    rival = np.maximum(similitudes[:, etiquetas != clase].max(axis=1), (x @ negativos.T).max(axis=1))
    if np.all((mejor >= similitud_minima) & (mejor-rival >= margen_minimo)):
        return clase
    return None
