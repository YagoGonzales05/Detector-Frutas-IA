
# FruitScan AI 🍎

Sistema de visión artificial para la identificación de frutas y la clasificación de su estado visual mediante aprendizaje automático y redes neuronales convolucionales.

**Universidad Nacional de Ingeniería**  
Facultad de Ciencias | Ingeniería Física  
Proyecto del curso de Introducción a Python para Ingeniería Física

## 1. Descripción del proyecto

FruitScan AI es una aplicación web que analiza fotografías mediante dos modelos de inteligencia artificial:

- Identificación de 36 tipos de alimentos del catálogo.
- Clasificación del estado visual.
- Filtrado de ilustraciones y objetos ajenos al catálogo.
- Presentación de resultados mediante una interfaz web.

Los estados visuales considerados son:

| Estado | Descripción |
|---|---|
| Recién | Apariencia visual saludable. |
| Leve | Presencia de manchas o deterioro localizado. |
| Podrido | Presencia de moho o deterioro visual extenso. |

El sistema evalúa características visibles y no determina la seguridad alimentaria del producto.

## 2. Tecnologías utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal |
| TensorFlow | Redes neuronales |
| Keras | Construcción y gestión de modelos |
| MobileNetV2 | Extracción de características |
| Scikit-learn | Regresión logística |
| SciPy | Optimización del modelo de estado |
| NumPy | Operaciones matriciales |
| OpenCV | Procesamiento de imágenes |
| Pillow | Manipulación de fotografías |
| Flask | Servidor web |
| TensorFlow Lite | Inferencia ligera |
| HTML, CSS y JavaScript | Interfaz de usuario |

## 3. Flujo de funcionamiento

```mermaid
flowchart TD
    A[Fotografía del usuario] --> B[Servidor Flask]
    B --> C[Preprocesamiento]
    C --> D[Filtro de textura]
    D --> E[Identificación mediante MobileNetV2]
    E --> F{Verificación del catálogo}
    F -->|Admitida| G[Modelo de estado visual]
    F -->|Rechazada| H[Aviso al usuario]
    G --> I[Presentación de resultados]
```

El sistema carga los modelos previamente entrenados y realiza inferencia sobre las imágenes recibidas.

No necesita volver a entrenar los modelos cada vez que el usuario realiza una consulta.

## 4. Arquitectura de los modelos

El proyecto emplea transfer learning mediante MobileNetV2, una arquitectura convolucional eficiente para el procesamiento de imágenes.

### Arquitectura del entrenamiento original

| Capa | Función |
|---|---|
| Input (100 x 100 x 3) | Recibe imágenes RGB. |
| MobileNetV2 | Extrae características visuales. |
| GlobalAveragePooling2D | Resume los mapas de características en un vector de 1280 componentes. |
| Dense (128, ReLU) | Aprende combinaciones de características. |
| Dropout (0.3) | Reduce el sobreajuste durante el entrenamiento. |
| Dense (Softmax) | Produce puntuaciones para las clases. |

MobileNetV2 utiliza pesos preentrenados en ImageNet. Durante el entrenamiento original se congelan sus pesos y se entrenan las capas clasificadoras.

### Identificación

El modelo de identificación utiliza características relacionadas con la forma, textura y apariencia de los alimentos.

La versión actual conserva los pesos del identificador de la entrega anterior y admite un catálogo de 36 tipos.

### Estado visual

Un segundo modelo analiza la apariencia de la fruta admitida y determina una de las tres categorías visuales.

Su cabeza clasificadora fue reajustada mediante optimización numérica con SciPy.

Para reducir la dependencia del encuadre, el sistema combina distintas vistas de la imagen.

## 5. Scikit-learn y regresión logística

La regresión logística es un algoritmo de aprendizaje supervisado utilizado para resolver problemas de clasificación.

### Entrenamiento ampliado

Archivo: `entrenar_ampliado.py`

El procedimiento consiste en:

1. Cargar el modelo MobileNetV2 entrenado.
2. Extraer las características de las imágenes.
3. Obtener vectores de 1280 componentes.
4. Entrenar un clasificador LogisticRegression.
5. Transferir sus coeficientes y sesgos a una capa Dense con activación Softmax.
6. Evaluar y guardar el modelo resultante.

Este script representa una alternativa de entrenamiento. Su ejecución reemplaza el identificador local y no debe confundirse con la inferencia de la versión distribuida.

### Filtro de textura

Archivo: `reajustar_textura.py`

Utiliza:

- StandardScaler para estandarizar características.
- LogisticRegression para distinguir fotografías de ilustraciones.
- NumPy para almacenar los coeficientes aprendidos.

Este filtro complementa el proceso de admisión de imágenes.

### Reajuste del estado visual

Archivo: `reajustar_estado.py`

El reajuste de estado utiliza SciPy y el método de optimización L-BFGS-B.

Se minimiza una función de pérdida basada en entropía cruzada ponderada y regularización.

Por tanto, el reajuste de estado no se realiza mediante scikit-learn.

## 6. Configuración del entrenamiento original

| Parámetro | Identificación | Estado visual |
|---|---:|---:|
| Tamaño de imagen | 100 x 100 | 100 x 100 |
| Batch size | 8 | 8 |
| Máximo de épocas | 5 | 8 |
| Optimizador | Adam | Adam |
| Learning rate inicial | 0.001 | 0.001 |
| Validación | 20 % | 20 % |
| Función de pérdida | Categorical crossentropy | Categorical crossentropy |

Se utilizan EarlyStopping y ReduceLROnPlateau para controlar el entrenamiento.

Los parámetros anteriores corresponden a los scripts originales, no a todos los reajustes posteriores.

## 7. Estructura del repositorio

### Aplicación principal

| Archivo | Función |
|---|---|
| `app.py` | Servidor Flask y recepción de imágenes. |
| `fruitscan.py` | Carga de modelos e inferencia. |
| `analisis_visual.py` | Procesamiento y análisis visual. |
| `admision.py` | Verificación de entradas. |
| `forma_color.py` | Análisis complementario de apariencia. |
| `textura_foto.py` | Características de textura. |

### Entrenamiento

| Archivo | Función |
|---|---|
| `train.py` | Entrenamiento original de identificación. |
| `train_estado.py` | Entrenamiento original de estado. |
| `entrenar_ampliado.py` | Clasificación mediante regresión logística. |
| `reajustar_estado.py` | Optimización del clasificador de estado. |
| `reajustar_textura.py` | Entrenamiento del filtro de textura. |

### Modelos y parámetros

- `modelo_identificacion.keras`
- `modelo_estado.keras`
- `clases_identificacion.json`
- `clases_estado.json`
- `banco_catalogo.npz`
- `referencias_forma.npz`
- `textura_foto.npz`
- `muestras_textura.npz`
- `datos_ajuste_estado.npz`

### Conjuntos de datos

| Carpeta | Contenido |
|---|---|
| `dataset/` | Imágenes para el modelo de estado. |
| `mis_frutas/` | Imágenes complementarias. |
| `muestra_fruits360/` | Muestra del conjunto Fruits-360. |
| `aumento_sintetico/` | Ejemplos sintéticos de apoyo. |
| `comprobacion/` | Evaluaciones y evidencias experimentales. |

### Interfaz y despliegue

- `templates/`: estructura de la interfaz.
- `static/`: estilos y recursos.
- `publicar/`: variante ligera de la aplicación.
- `fruitscan_lite.py`: inferencia ligera.
- `preparar_vercel.py`: preparación del despliegue.
- `vercel.json`: configuración de Vercel.

## 8. Resultados experimentales

Comparación interna entre la versión anterior y la actual.

| Prueba | Anterior | Actual |
|---|---:|---:|
| Identificación en Fruits-360 | 925/978 | 925/978 |
| Variaciones de iluminación y encuadre | 105/144 | 129/144 |
| Composiciones con fondos de colores | 0/108 | 83/108 |
| Identificación y estado simultáneos | 61/88 | 72/88 |
| Estado visual aislado | 65/88 | 76/88 |
| Rechazo de gráficos y otros objetos | 59/62 | 61/62 |
| Coincidencia con etiquetas históricas de estado | 266/327 | 194/327 |

La identificación en la muestra de Fruits-360 alcanza aproximadamente 94.58 % de aciertos.

Las métricas corresponden a pruebas internas y no garantizan el mismo rendimiento en fotografías externas independientes.

Los resultados detallados están disponibles en:

- [Resultados experimentales](comprobacion/RESULTADOS.md)
- [Predicciones](comprobacion/predicciones.csv)

## 9. Instalación y ejecución

### Windows

Requisito: Python 3.12.

Ejecutar:

```bat
ABRIR_FRUITSCAN.cmd
```

### Ejecución manual

```bash
python -m venv .venv
```

Activar el entorno virtual e instalar las dependencias:

```bash
pip install -r requirements.txt
```

Iniciar el servidor:

```bash
python app.py
```

Abrir en el navegador la dirección indicada por Flask.

### Dependencias adicionales de entrenamiento

```bash
pip install scikit-learn scipy
```

## 10. Reproducción de evaluaciones

```bash
python evaluar_identificacion.py
python evaluar_conjunto.py comprobacion/reserva_estado_36.csv
python evaluar_conjunto.py comprobacion/revision_ciega.csv
```

Los scripts de reajuste pueden ejecutarse mediante:

```bash
python reajustar_estado.py
python reajustar_textura.py
```

El entrenamiento original de identificación requiere disponer del conjunto Fruits-360 con sus carpetas Training y Test.

Los scripts de entrenamiento pueden generar o reemplazar modelos. Se recomienda ejecutarlos sobre una copia del proyecto.

## 11. Limitaciones

- Sensibilidad a condiciones de iluminación y encuadre.
- Posibles confusiones entre alimentos visualmente similares.
- Clasificación limitada a las especies del catálogo.
- Dificultad para distinguir deterioro leve.
- Necesidad de validación con fotografías externas independientes.
- Diferencias entre las etiquetas históricas y las revisiones visuales.

## 12. Trabajo futuro

- Ampliación y balanceo de los conjuntos de datos.
- Evaluación con fotografías independientes.
- Mejora del reconocimiento de objetos fuera del catálogo.
- Optimización de los modelos para dispositivos móviles.
- Mejora de la clasificación del deterioro visual.

---

**FruitScan AI | Ingeniería Física - UNI**

Proyecto académico de visión artificial y aprendizaje automático.
