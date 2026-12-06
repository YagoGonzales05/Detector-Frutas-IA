# Comparación interna de FruitScan

La columna «Anterior» corresponde a FruitScan-Estado-Visual. La columna «Actual» usa la misma entrada y las tres etiquetas acordadas. Una identificación rechazada cuenta como fallo para una fruta del catálogo. Las cifras de estado aislado miden el modelo de estado aun si el filtro emitió un aviso. El usuario solo ve el estado cuando el flujo admite la fruta.

| Prueba | Anterior | Actual |
|---|---:|---:|
| Tipo correcto en las 978 fotos de Fruits-360 | 925 | 925 |
| Tipo correcto en 144 variaciones de brillo, margen y compresión | 105 | 129 |
| Tipo correcto en 108 composiciones con fondo gris, verde u ocre | 0 | 83 |
| Tipo y estado correctos a la vez en las 88 fotos del catálogo con ambos datos anotados | 61 | 72 |
| Estado aislado correcto en esas mismas 88 fotos | 65 | 76 |
| Rechazo correcto en 62 controles de gráficos y otros objetos | 59 | 61 |
| Rechazo correcto en 31 tomas de productos fuera del catálogo, dentro de la revisión de 70 | 28 | 31 |
| Estado aislado correcto en 50 de las 70 tomas con apariencia anotada | 39 | 46 |
| Estado aislado correcto en la prueba anterior de 27 casos revisados | 25 | 27 |
| Estado aislado correcto en la prueba anterior de 26 casos del catálogo | 23 | 24 |
| Coincidencia de estado aislado con las etiquetas históricas de 327 archivos | 266 | 194 |

En las 978 fotos se obtuvieron 16 identificaciones equivocadas y 37 avisos en ambas versiones. En las 144 variaciones hubo 9 identificaciones equivocadas y 6 avisos en la versión actual, frente a 3 identificaciones equivocadas y 36 avisos antes. En las 108 composiciones con otros fondos hubo 4 identificaciones equivocadas y 21 avisos. Los cambios de fondo, iluminación y encuadre se aplicaron a fotos del catálogo. Las composiciones sirven para probar el tratamiento de la imagen.

## Estado en las 88 fotos con lectura visual

| Etiqueta esperada | Cantidad | Aciertos del modelo anterior | Aciertos del modelo actual |
|---|---:|---:|---:|
| Recién | 66 | 61 | 64 |
| Leve | 16 | 3 | 7 |
| Podrido | 6 | 1 | 5 |

De las 108 fotos elegidas en 36 especies, 20 quedaron con estado sin anotar por ambigüedad. El cálculo conjunto exige acertar la especie y el estado en la misma foto. Ocho de las 16 fotos con daño leve acabaron como Recién y una como Podrido en el flujo actual. En el filtro de controles, una ilustración JPEG recibió la etiqueta Cereza. El GIF de varios fotogramas produjo un aviso sin etiquetas.

## Por qué importa la etiqueta de referencia

El grupo histórico combina colecciones y contiene fotogramas repetidos o parecidos. En particular, al agrupar por similitud las 99 tomas históricas etiquetadas Leve se obtienen siete grupos a la distancia usada en la auditoría. Sus representantes muestran fresas, pepinos, tomates y sandía cortada, con apariencia y presencia de manchas distintas. Frente a esas etiquetas, el modelo anterior acertó 40 de 99 y el actual 0 de 99. En los otros dos estados históricos, el modelo actual coincidió en 85 de 116 Recién y 109 de 112 Podrido. La revisión visual y las etiquetas históricas miden criterios que discrepan. El resultado histórico debe conservarse al presentar la comparación.

Las pruebas se usaron durante el desarrollo, pueden compartir variedades y tomas próximas con el entrenamiento y algunas colecciones se solapan. Sus resultados se presentan por separado. La generalización a fotografías independientes de celular y a todas las frutas ajenas al catálogo sigue pendiente. Los recortes de capturas aportados por el usuario son comprobaciones adicionales y están excluidos de las métricas anteriores.

La inferencia se verificó sobre los tensores de los modelos Lite con los operadores implementados en NumPy. Se cotejaron las matrices de los clasificadores con sus archivos Keras. El arranque nativo en Windows con TensorFlow y Flask queda sin verificar en esta revisión.
