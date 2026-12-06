"""Descriptor de silueta y color para objetos aislados sobre fondo claro."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from functools import lru_cache


def descriptor(imagen):
    rgb = imagen.convert("RGB")
    rgb.thumbnail((140, 140), Image.Resampling.LANCZOS)
    pix = np.asarray(rgb)
    borde = np.concatenate((pix[0], pix[-1], pix[:, 0], pix[:, -1]))
    if (borde.min(1) > 220).mean() < .78:
        return None
    mascara = Image.fromarray(np.uint8(pix.min(2) < 205)*255).filter(ImageFilter.MedianFilter(3))
    caja = mascara.getbbox()
    if caja is None:
        return None
    parte = np.asarray(mascara.crop(caja)) > 0
    alto, ancho = parte.shape
    if min(alto, ancho) < 8:
        return None
    hsv = np.asarray(rgb.crop(caja).convert("HSV"))[parte] / 255.
    h, s, v = hsv.T
    hist = np.histogram(h, bins=18, range=(0,1), weights=s)[0]
    hist = np.sqrt(hist / max(hist.sum(), .001))
    # La forma compara el ancho con el alto y la ocupación de la silueta.
    forma = [np.log(ancho/alto), parte.mean()]
    segmentos = np.array_split(parte, 5, axis=0)
    return np.r_[hist, np.quantile(s,(.15,.5,.85)),np.quantile(v,(.15,.5,.85)),
                 forma, [seg.mean() for seg in segmentos]].astype(np.float32)


@lru_cache(maxsize=1)
def referencias():
    with np.load(Path(__file__).with_name("referencias_forma.npz")) as datos:
        return datos["x"], datos["y"], datos["escala"]


def contrastar(imagen, prediccion, clases):
    vector = descriptor(imagen)
    if vector is None:
        return None, None
    x, y, escala = referencias()
    distancias = np.mean(((x-vector)/escala)**2, axis=1)
    nombres = [n for n, i in sorted(clases.items(), key=lambda par: par[1])]
    distancia = np.array([distancias[y == nombre].min() if np.any(y == nombre)
                          else np.inf for nombre in nombres])
    indice = int(distancia.argmin())
    if distancia[indice] > .12 or prediccion[indice] < .02:
        return None, None
    evidencia = -distancia/.013 + .2*np.log(np.maximum(prediccion, 1e-8))
    pesos = np.exp(evidencia - evidencia.max())
    fraccion = pesos[indice]/pesos.sum()
    if fraccion >= .65:
        return nombres[indice], round(float(fraccion)*100, 2)
    return None, None
