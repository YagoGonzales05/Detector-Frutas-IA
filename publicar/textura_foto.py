"""Medidas de textura dentro del objeto para distinguir fotos e ilustraciones."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


def medidas(imagen):
    muestra = imagen.convert("RGB")
    muestra.thumbnail((224, 224), Image.Resampling.LANCZOS)
    pix = np.asarray(muestra, dtype=np.int32)
    if min(pix.shape[:2]) < 3:
        return None
    borde = np.concatenate((pix[0], pix[-1], pix[:, 0], pix[:, -1]))
    fondo = np.median(borde, axis=0)
    uniforme = (np.abs(borde - fondo).max(axis=1) < 16).mean() > .72
    activo = np.abs(pix - fondo).max(axis=2) > 24 if uniforme else np.ones(pix.shape[:2], dtype=bool)
    colores = pix[activo]
    if len(colores) < 36:
        return None
    codigos = (colores[:, 0] * 256 + colores[:, 1]) * 256 + colores[:, 2]
    _, cuentas = np.unique(codigos, return_counts=True)
    exactos = np.sort(cuentas)[-5:].sum() / len(colores)
    agrupados = (colores[:, 0] // 8) * 1024 + (colores[:, 1] // 8) * 32 + colores[:, 2] // 8
    hist = np.bincount(agrupados, minlength=32768)
    dominantes = np.partition(hist, -8)[-8:].sum() / len(colores)

    centro = pix[1:-1, 1:-1]
    interior = (activo[1:-1, 1:-1] & activo[:-2, 1:-1] & activo[2:, 1:-1]
                & activo[1:-1, :-2] & activo[1:-1, 2:])
    if not interior.any():
        return None
    dx = pix[1:-1, 2:] - pix[1:-1, :-2]
    dy = pix[2:, 1:-1] - pix[:-2, 1:-1]
    curvatura = (4 * centro - pix[2:, 1:-1] - pix[:-2, 1:-1]
                 - pix[1:-1, 2:] - pix[1:-1, :-2])
    grad = np.maximum(np.abs(dx), np.abs(dy)).max(2)[interior]
    lap = np.abs(curvatura).max(2)[interior]
    return np.array([exactos, dominantes, len(cuentas) / len(colores),
                     *[(grad <= t).mean() for t in (1, 4, 12, 28)],
                     *[(lap <= t).mean() for t in (1, 3, 7, 16)],
                     *np.log1p(np.quantile(grad, [.5, .85, .97])),
                     *np.log1p(np.quantile(lap, [.5, .85, .97]))])


@lru_cache(maxsize=1)
def pesos_textura():
    with np.load(Path(__file__).with_name("textura_foto.npz")) as datos:
        return datos["coef"], datos["sesgo"].item()


def parece_grafico(imagen):
    valores = medidas(imagen)
    if valores is None:
        return True
    coef, sesgo = pesos_textura()
    return bool((valores[0] > .16 and valores[1] > .58) or valores[0] > .48
                or valores @ coef + sesgo > np.log(4.0))
