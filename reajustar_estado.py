"""Reproduce el ajuste supervisado de estado. La salida se guarda en una copia."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

BASE = Path(__file__).resolve().parent


def ajustar_cabeza(datos):
    x = datos["x"]
    clases = datos["y"]
    pesos = datos["pesos"].astype(np.float32)
    oculta = datos["oculta"].copy()
    sesgo_oculto = datos["sesgo_oculto"].copy()

    activaciones = np.maximum(0, x @ oculta.T + sesgo_oculto)
    conservar = np.argsort(activaciones.std(axis=0))[6:]
    reservar = np.setdiff1d(np.arange(len(oculta)), conservar)
    matriz = np.column_stack((x, activaciones[:, conservar], np.ones(len(x), dtype=np.float32)))
    escala = np.maximum(matriz.std(axis=0), .4)
    escala[-1] = 1
    matriz /= escala
    objetivos = np.eye(3, dtype=np.float32)[clases]

    def perdida(vector):
        coef = vector.astype(np.float32).reshape(-1, 3)
        logits = matriz @ coef
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        errores = (np.exp(log_prob) - objetivos) * pesos[:, None]
        entropia = -(pesos * (log_prob * objetivos).sum(axis=1)).sum()
        coste = float(entropia + .06 * (coef * coef).sum())
        grad = matriz.T @ errores + .12 * coef
        return coste, grad.ravel().astype(np.float64)

    ajuste = minimize(perdida, np.zeros(matriz.shape[1] * 3), jac=True, method="L-BFGS-B",
                      options={"maxiter": 110, "ftol": 1e-10, "gtol": 2e-6})
    if not np.isfinite(ajuste.fun) or not np.isfinite(ajuste.x).all():
        raise ValueError("El ajuste produjo parámetros no finitos.")
    coef = ajuste.x.astype(np.float32).reshape(-1, 3) / escala[:, None]
    n = x.shape[1]
    salida = np.zeros((3, len(oculta)), dtype=np.float32)
    salida[:, conservar] = coef[n:-1].T
    # ReLU(z) - ReLU(-z) permite incorporar un término lineal a la misma red Keras.
    for clase, (pos, neg) in enumerate(reservar.reshape(3, 2)):
        oculta[pos] = coef[:n, clase]
        oculta[neg] = -oculta[pos]
        sesgo_oculto[[pos, neg]] = 0
        salida[clase, pos] = 1
        salida[clase, neg] = -1
    return (oculta.T, sesgo_oculto), (salida.T, coef[-1])


def main():
    import tensorflow as tf

    with np.load(BASE / "datos_ajuste_estado.npz") as datos:
        oculta, salida = ajustar_cabeza(datos)
    modelo = tf.keras.models.load_model(BASE / "modelo_estado.keras", compile=False)
    modelo.get_layer("dense").set_weights(oculta)
    modelo.get_layer("dense_1").set_weights(salida)
    destino = BASE / "estado_reajustado.keras"
    modelo.save(destino)
    print(f"Modelo guardado en {destino}")


if __name__ == "__main__":
    main()
