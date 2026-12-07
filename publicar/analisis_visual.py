"""Preparación y decisión compartidas por Keras y Lite."""
import numpy as np
from admision import aspecto_grafico, banco, compatible, consenso_catalogo
from forma_color import contrastar
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError


class ImagenAnimada(ValueError):
    pass


def leer_rgb(archivo):
    try:
        with Image.open(archivo) as original:
            if getattr(original, "n_frames", 1) > 1:
                raise ImagenAnimada("La imagen tiene varios fotogramas. Sube una fotografía fija de la fruta.")
            if original.width * original.height > 24_000_000:
                raise ValueError("La imagen es muy grande. Reduce su resolución.")
            orientada = ImageOps.exif_transpose(original)
            if "A" in orientada.getbands() or "transparency" in orientada.info:
                capa = orientada.convert("RGBA")
                rgb = Image.new("RGB", capa.size, "white")
                rgb.paste(capa, mask=capa.getchannel("A"))
            else:
                rgb = orientada.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("No se pudo leer la imagen.") from error
    return rgb


def vistas_base(rgb):
    completa = rgb.resize((100, 100), Image.Resampling.NEAREST)
    rgb = rgb.copy()
    rgb.thumbnail((220, 220), Image.Resampling.LANCZOS)
    pix = np.asarray(rgb, dtype=np.float32)
    borde = np.concatenate((pix[0], pix[-1], pix[:, 0], pix[:, -1]))
    if np.max(np.ptp(pix, axis=(0, 1))) < 8:
        return []
    if (np.min(borde, axis=1) > 230).mean() > 0.85:
        vistas = (completa, ImageOps.mirror(completa))
        return [(np.asarray(v, dtype=np.float32) / 127.5 - 1)[None] for v in vistas]
    # Comparar color y luminosidad con una muestra del fondo en los bordes.
    muestras = borde[::max(1, len(borde) // 64)]
    distancia = np.full(pix.shape[:2], np.inf)
    for color in muestras:
        distancia = np.minimum(distancia, np.sum((pix - color) ** 2, axis=-1))
    mascara = Image.fromarray(np.uint8(distancia > 38 ** 2) * 255)
    mascara = mascara.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.MaxFilter(5))
    fraccion = np.asarray(mascara).mean() / 255
    encuadre = rgb
    if 0.08 < fraccion < 0.90 and mascara.getbbox():
        # Conserva la textura dentro de la silueta aunque se parezca al fondo.
        extendida = ImageOps.expand(mascara, border=1, fill=0)
        ImageDraw.floodfill(extendida, (0, 0), 128)
        mascara = extendida.crop((1, 1, rgb.width + 1, rgb.height + 1)).point(lambda x: 0 if x == 128 else 255)
        encuadre = Image.composite(rgb, Image.new("RGB", rgb.size, "white"), mascara)
        encuadre = encuadre.crop(mascara.getbbox())
    centrada = ImageOps.pad(encuadre, (100, 100), method=Image.Resampling.LANCZOS, color="white")
    return [(np.asarray(v, dtype=np.float32) / 127.5 - 1)[None] for v in (completa, centrada)]


def decidir(predicciones, etiquetas, minimo):
    """Exige acuerdo entre vistas y un puntaje medio mínimo."""
    if len(predicciones) == 0:
        return None, None
    original, alternativa = (np.asarray(p).reshape(-1) for p in predicciones)
    indice = int(original.argmax())
    puntaje = float((original[indice] + alternativa[indice]) / 2)
    if indice != int(alternativa.argmax()) or puntaje < minimo:
        return None, None
    nombre = next(nombre for nombre, i in etiquetas.items() if i == indice)
    return nombre, round(100 * puntaje, 2)


def preparar_vistas(archivo):
    return vistas_base(leer_rgb(archivo))


def entrada(imagen):
    pixeles = np.asarray(imagen.resize((100, 100), Image.Resampling.LANCZOS), dtype=np.float32)
    return (pixeles / 127.5 - 1)[None]


def recortes(imagen):
    ancho, alto = imagen.size
    for cx, cy in ((.5, .5), (.35, .5), (.65, .5), (.5, .35), (.5, .65)):
        caja = (int((cx-.315)*ancho), int((cy-.315)*alto),
                max(1, round((cx+.315)*ancho)), max(1, round((cy+.315)*alto)))
        yield entrada(imagen.crop(caja))


def puntajes(modelo, vistas):
    return np.stack([np.asarray(modelo(v)).reshape(-1) for v in vistas])


def centrar_objeto(imagen):
    """Centra el objeto cuando puede separarse de un fondo de color uniforme."""
    miniatura = imagen.copy()
    miniatura.thumbnail((320, 320))
    rgb = np.asarray(miniatura)
    bordes = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    fondo = np.median(bordes, axis=0)
    distancia_borde = np.max(np.abs(bordes.astype(np.int16) - fondo), axis=1)
    if (distancia_borde < 16).mean() < .85:
        return imagen
    distancia = np.max(np.abs(rgb.astype(np.int16) - fondo), axis=2)
    blanco = (bordes.min(axis=1) >= 228).mean() >= .85
    silueta = rgb.min(axis=2) < 208 if blanco else distancia > 30
    mascara = Image.fromarray(silueta.astype(np.uint8) * 255)
    zona = mascara.filter(ImageFilter.MedianFilter(3)).getbbox()
    if zona is None:
        return imagen
    x, y, derecha, abajo = zona
    ancho, alto = miniatura.size
    if (derecha-x)*(abajo-y) >= .82*ancho*alto or min(derecha-x, abajo-y) < 8:
        return imagen
    escala_x, escala_y = imagen.width/ancho, imagen.height/alto
    if not blanco:
        # Rellenar huecos preserva manchas de la cáscara que comparten color con el fondo.
        exterior = ImageOps.expand(mascara.filter(ImageFilter.MedianFilter(3)), 1, fill=0)
        ImageDraw.floodfill(exterior, (0, 0), 128)
        interior = exterior.crop((1, 1, ancho + 1, alto + 1)).point(lambda v: 0 if v == 128 else 255)
        imagen = Image.composite(imagen, Image.new("RGB", imagen.size, "white"),
                                 interior.resize(imagen.size, Image.Resampling.BILINEAR))
    objeto = imagen.crop((int(x*escala_x), int(y*escala_y),
                          round(derecha*escala_x), round(abajo*escala_y)))
    lado = max(1, round(max(objeto.size)*1.08))
    return ImageOps.pad(objeto, (lado, lado), color="white").resize((116, 116), Image.Resampling.LANCZOS)


def identificar(imagen, vistas, predecir, clases):
    if not vistas:
        return None, None
    pred = puntajes(predecir, vistas)
    fruta, porcentaje = decidir(pred, clases, .60)
    if fruta:
        return fruta, porcentaje
    encuadre = centrar_objeto(imagen)
    if encuadre is not imagen:
        extra = puntajes(predecir, (entrada(encuadre), entrada(ImageOps.mirror(encuadre))))
        candidato, puntaje = decidir(extra, clases, .68)
        if candidato:
            if puntaje < 85:
                completa = np.asarray(predecir(entrada(imagen))).reshape(-1)
                if int(completa.argmax()) != clases[candidato]:
                    alternativa, apoyo = contrastar(imagen, (completa + extra.sum(axis=0))/3, clases)
                    if alternativa and apoyo > puntaje:
                        return alternativa, apoyo
            return candidato, puntaje
    general = puntajes(predecir, [entrada(imagen)])[0]
    locales = puntajes(predecir, recortes(imagen))
    promedio = locales.mean(axis=0)
    indice = int(promedio.argmax())
    if (general.argmax() == indice and general[indice] >= .25
            and (locales.argmax(axis=1) == indice).sum() >= 4 and promedio[indice] >= .75):
        nombre = next(k for k, v in clases.items() if v == indice)
        return nombre, round(float(promedio[indice])*100, 2)
    fotos = extra.mean(axis=0) if encuadre is not imagen else general
    return contrastar(imagen, (general+fotos)/2, clases)


def clasificar_estado(imagen, predecir, estados, clase=None, extraer=None):
    """Combina el aspecto completo con detalles locales de la misma fotografía."""
    objeto = centrar_objeto(imagen)
    original = np.asarray(predecir(entrada(imagen))).reshape(-1)
    centrada = np.asarray(predecir(entrada(objeto))).reshape(-1) if objeto is not imagen else original
    espejo = np.asarray(predecir(entrada(ImageOps.mirror(objeto)))).reshape(-1)
    detalles = puntajes(predecir, recortes(objeto)).mean(axis=0)
    prob = .40 * original + .20 * centrada + .20 * espejo + .20 * detalles
    indice = int(prob.argmax())
    estado = next(nombre for nombre, i in estados.items() if i == indice)
    return estado, round(float(prob[indice]) * 100, 2)


def aviso(mensaje):
    return dict(aviso=mensaje, fruta=None, estado=None, confianza_fruta=None, confianza_estado=None)


def rescatar_foto(imagen, objeto, predecir, clases, extraer):
    """Admite una foto externa solo con acuerdo del modelo y apoyo del catálogo."""
    vistas = [entrada(imagen)]
    if objeto is not imagen:
        vistas.append(entrada(objeto))
    vistas.append(entrada(ImageOps.mirror(objeto)))
    probabilidades = puntajes(predecir, vistas)
    promedio = probabilidades.mean(axis=0)
    indice = int(promedio.argmax())
    nombre = next((n for n, i in clases.items() if i == indice), None)
    nombres = {i: n for n, i in clases.items()}
    top = [(nombres.get(int(i), str(i)), round(float(promedio[i]) * 100, 2))
           for i in np.argsort(promedio)[-3:][::-1]]
    print("FRUITSCAN DIAG top3:", top, flush=True)
    if not nombre or nombre == "Sin fruta" or len(promedio) < 2:
        return None
    rival = float(np.max(np.delete(promedio, indice)))
    print("FRUITSCAN DIAG margen:", round(float(promedio[indice] - rival), 3), flush=True)
    if promedio[indice] < .55 or promedio[indice] - rival < .15:
        return None
    acuerdo = (probabilidades.argmax(axis=1) == indice) & (probabilidades[:, indice] >= .50)
    print("FRUITSCAN DIAG acuerdo:", acuerdo.tolist(), flush=True)
    if np.count_nonzero(acuerdo) < 2:
        return None

    centro, referencias, etiquetas, negativos = banco()
    x = np.stack([np.asarray(extraer(v)).reshape(-1) for v in vistas]) - centro
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    similitudes = x @ referencias.T
    misma = similitudes[:, etiquetas == indice]
    if misma.shape[1] == 0:
        return None
    apoyo = misma.max(axis=1)
    ajeno = (x @ negativos.T).max(axis=1)
    evidencia = (
        (apoyo >= .32)
        & (apoyo >= similitudes.max(axis=1) - .18)
        & (apoyo >= ajeno + .02)
    )
    print("FRUITSCAN DIAG referencias:", apoyo.tolist(), "negativos:", ajeno.tolist(), "evidencia:", evidencia.tolist(), flush=True)
    if np.count_nonzero(acuerdo & evidencia) < 2:
        return None
    return dict(fruta=nombre, confianza_fruta=round(float(promedio[indice])*100, 2))


def validar_prediccion_fuerte(imagen, vistas, predecir, clases, extraer, fruta):
    """Busca apoyo para la clase inicial, sin sustituirla por otra."""
    indice = clases[fruta]
    objeto = centrar_objeto(imagen)
    candidatas = list(vistas) + [entrada(imagen), entrada(ImageOps.mirror(imagen))]
    if objeto is not imagen:
        candidatas += [entrada(objeto), entrada(ImageOps.mirror(objeto))]
    candidatas += list(recortes(objeto))
    # No repetir entradas idénticas.
    unicas = []
    usadas = set()
    for v in candidatas:
        clave = v.tobytes()
        if clave not in usadas:
            usadas.add(clave)
            unicas.append(v)
    pred = puntajes(predecir, unicas)
    acuerdo = (pred.argmax(axis=1) == indice) & (pred[:, indice] >= .75)
    if not np.any(acuerdo):
        return False
    centro, referencias, etiquetas, negativos = banco()
    seleccion = [v for v, ok in zip(unicas, acuerdo) if ok]
    x = np.stack([np.asarray(extraer(v)).reshape(-1) for v in seleccion]) - centro
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    similitudes = x @ referencias.T
    misma = similitudes[:, etiquetas == indice]
    if misma.shape[1] == 0:
        return False
    apoyo = misma.max(axis=1)
    ajeno = (x @ negativos.T).max(axis=1)
    evidencia = ((apoyo >= .32) & (apoyo >= ajeno + .02)
                 & (apoyo >= similitudes.max(axis=1) - .18))
    print("FRUITSCAN PRIORIDAD V2:", fruta, "apoyo:", apoyo.tolist(),
          "negativos:", ajeno.tolist(), "valida:", evidencia.tolist(), flush=True)
    return bool(np.any(evidencia))


def admitir(imagen, predecir_fruta, frutas, extraer):
    if aspecto_grafico(imagen):
        print("FRUITSCAN DIAG rechazo por textura", flush=True)
        return aviso("Esta imagen parece un dibujo, un logotipo o un gráfico. Sube una fotografía real de la fruta.")
    vistas = vistas_base(imagen)
    if not vistas:
        return aviso("La imagen no contiene suficiente información visual.")
    fruta, confianza = identificar(imagen, vistas, predecir_fruta, frutas)
    print("FRUITSCAN PRIORIDAD V2 identificacion inicial:", fruta, confianza, flush=True)
    if fruta == "Sin fruta":
        return aviso("No se reconoce una fruta del catálogo en esta foto.")
    # Una identificación inicial fuerte no puede cambiar de especie en el rescate.
    if fruta and confianza is not None and confianza >= 90:
        if validar_prediccion_fuerte(imagen, vistas, predecir_fruta, frutas, extraer, fruta):
            return dict(fruta=fruta, confianza_fruta=confianza)
        return aviso("La identificación inicial no pudo verificarse con el catálogo. Prueba otra fotografía.")
    objeto = centrar_objeto(imagen)
    base = np.asarray(extraer(entrada(imagen))).reshape(-1)
    vectores = [base]
    if objeto is not imagen:
        vectores.append(np.asarray(extraer(entrada(objeto))).reshape(-1))
    segunda = np.asarray(extraer(entrada(ImageOps.mirror(objeto)))).reshape(-1)
    if fruta and compatible(vectores, frutas[fruta]):
        # Un parecido muy claro en dos vistas puede corregir una confusión entre especies.
        vecino = consenso_catalogo([vectores[-1], segunda], similitud_minima=.85, margen_minimo=.10)
        if vecino is not None and vecino != frutas[fruta]:
            nombre = next((n for n, i in frutas.items() if i == vecino), None)
            if nombre and nombre != "Sin fruta":
                return dict(fruta=nombre, confianza_fruta=None)
        return dict(fruta=fruta, confianza_fruta=confianza)
    indice = consenso_catalogo([base, segunda])
    if indice is None and len(vectores) == 2:
        indice = consenso_catalogo([vectores[1], segunda])
    if indice is not None:
        nombre = next((n for n, i in frutas.items() if i == indice), None)
        if nombre and nombre != "Sin fruta":
            return dict(fruta=nombre, confianza_fruta=None)
    # En una escena con hojas o varias piezas, el fondo puede dominar el vector global.
    # Exigir que todos los recortes apoyen la clase y que el banco confirme su aspecto.
    if fruta and confianza is not None and confianza >= 80:
        locales = list(recortes(objeto))
        indice = frutas[fruta]
        probabilidades = puntajes(predecir_fruta, locales)
        if np.all(probabilidades[:, indice] >= .90):
            rasgos = [np.asarray(extraer(v)).reshape(-1) for v in locales]
            if compatible(rasgos, indice):
                return dict(fruta=fruta, confianza_fruta=confianza)

    # Segunda oportunidad para fotos externas: no se omite el filtro de gráficos
    # ni la evidencia del catálogo. Los umbrales deben validarse con fotos nuevas.
    recuperada = rescatar_foto(imagen, objeto, predecir_fruta, frutas, extraer)
    if recuperada is not None:
        if not (fruta and confianza is not None and confianza >= 90
                and recuperada["fruta"] != fruta):
            return recuperada

    return aviso("No se reconoce una fruta del catálogo en esta foto. Consulta el catálogo o prueba otra fotografía.")


def evaluar(archivo, predecir_fruta, frutas, predecir_estado, estados, extraer):
    try:
        imagen = leer_rgb(archivo)
    except ImagenAnimada as error:
        return aviso(str(error))
    resultado = admitir(imagen, predecir_fruta, frutas, extraer)
    if resultado.get("aviso"):
        return resultado
    resultado["estado"], resultado["confianza_estado"] = clasificar_estado(imagen, predecir_estado, estados, resultado["fruta"], extraer)
    return resultado
