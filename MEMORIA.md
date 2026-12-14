# Memoria de trabajo · Clasificación de flores con una CNN

## Objetivo y punto de partida

El objetivo es clasificar una fotografía según el tipo de flor que aparece.
El cuaderno de la asignatura sobre lengua de signos sirvió de referencia para
la carga de imágenes, el entrenamiento con Keras y el cálculo de métricas.
Para trabajar en local se separaron el entrenamiento, la evaluación y la
predicción en tres scripts.

## Registro de progreso

| Hito | Evidencia | Estado |
| --- | --- | --- |
| Revisión del ejemplo y del enunciado | Cuaderno de la asignatura y requisitos descritos en el README | Hecho |
| Proyecto local en Keras | `train.py`, `evaluate.py` y `predict.py` | El flujo inicial se probó con imágenes sintéticas |
| Diseño de la comparación | Cuatro configuraciones con la misma arquitectura y particiones | Implementado |
| Preparación del conjunto de flores | Fuente, reparto y recuento por partición | Hecho el 14 de diciembre de 2026 |
| Entrenamiento y selección | Historiales y curvas en `outputs/entrenamiento-metal/` | Completado. Referencia seleccionada con 70,65 % en validación |
| Evaluación final | Matriz de confusión y métricas por clase en la sección Prueba final | Completada. Queda seleccionar ejemplos visuales para la defensa |

Anotar la fecha y el cambio en cada nuevo hito, junto con el archivo o resultado
que permite comprobarlo. Si una variante empeora, conservar su resultado
y explicar qué se observó.

## Datos

Se usaron las fotos de [TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers). Para reproducir el reparto, se recorren las clases y los nombres de los JPG por orden alfabético. Se agrupan las copias idénticas por SHA-256, se barajan los grupos de cada clase con un único generador inicializado con la semilla 1337 y se asignan por orden usando los cortes redondeados del 80 % y 90 % del total de la clase. Se comprobó que los archivos idénticos quedaran en la misma partición y que se cumplieran los mínimos por clase.

Se excluyeron del reparto los archivos con contenido idéntico y etiquetas contradictorias. Los originales se conservan en la carpeta de descarga. Archivos excluidos:

- `roses/15922772266_1167a06620.jpg`
- `tulips/15922772266_1167a06620.jpg`

| Clase | Entrenamiento | Validación | Prueba | Total |
| --- | ---: | ---: | ---: | ---: |
| daisy | 506 | 64 | 63 | 633 |
| dandelion | 718 | 90 | 90 | 898 |
| roses | 512 | 64 | 64 | 640 |
| sunflowers | 559 | 70 | 70 | 699 |
| tulips | 638 | 80 | 80 | 798 |
| **Total** | 2933 | 368 | 367 | 3668 |

El análisis de errores figura en la sección Prueba final. Queda incorporar ejemplos de fotos.

## Diseño experimental

| Variante | Aumento | Tasa de Adam | Dropout | Comparación |
| --- | --- | --- | --- | --- |
| Referencia | No | 0,001 | 0,25 | Establece el primer resultado |
| Aumento | Sí | 0,001 | 0,25 | Mide el efecto del aumento frente a la referencia |
| Tasa menor | Sí | 0,0003 | 0,25 | Mide el efecto de la tasa frente a la variante con aumento |
| Dropout mayor | Sí | 0,001 | 0,40 | Mide el efecto del dropout frente a la variante con aumento |

Documentar la semilla, el tamaño de lote, el máximo de épocas y el criterio de
selección. La CNN recibe imágenes RGB de 150 × 150 píxeles y minimiza la
entropía cruzada. Para cada imagen, la pérdida es el negativo del logaritmo
de la probabilidad asignada a la clase correcta. El entrenamiento favorece
asignar más probabilidad a esa clase.

## Resultados de entrenamiento

Se completó el entrenamiento en la GPU del Mac M4 con semilla 1337, lotes
de 32 y un máximo de 30 épocas por variante. El modelo seleccionado fue
la CNN de referencia, con 260 aciertos sobre 368 fotos de validación.

| Variante | Épocas ejecutadas | Mejor época | Exactitud de entrenamiento en la mejor época | Exactitud de validación en la mejor época |
| --- | ---: | ---: | ---: | ---: |
| Referencia | 30 | 30 | 75,18 % | 70,65 % |
| Aumento | 17 | 12 | 62,70 % | 64,40 % |
| Tasa menor | 15 | 10 | 56,43 % | 54,89 % |
| Dropout mayor | 17 | 12 | 64,34 % | 64,40 % |

La referencia pasó del 44,02 % en validación en la primera época al 70,65 %
en la última. En la época 12, la variante con aumento alcanzó el 64,40 %
frente al 62,77 % de la referencia en esa misma época. La referencia obtuvo
el mejor resultado global al continuar hasta la época 30. Entre las variantes
con aumento, subir el dropout no cambió la mejor exactitud y bajar la tasa
de aprendizaje la redujo en 9,51 puntos porcentuales en esta ejecución.

El límite de 30 épocas coincidió con el máximo observado para la referencia.
Las otras tres variantes terminaron por parada temprana. Los historiales,
curvas y el modelo seleccionado están en `outputs/entrenamiento-metal/`.

## Prueba final y defensa

Se evaluó la CNN de referencia seleccionada por validación. Acertó **270 de
367 fotos (73,57 %)**. El F1 macro fue **0,73**.

| Clase | Precisión | Recall | F1 | Fotos |
| --- | ---: | ---: | ---: | ---: |
| Margaritas | 0,68 | 0,84 | 0,75 | 63 |
| Dientes de león | 0,80 | 0,82 | 0,81 | 90 |
| Rosas | 0,61 | 0,55 | 0,58 | 64 |
| Girasoles | 0,82 | 0,86 | 0,84 | 70 |
| Tulipanes | 0,73 | 0,60 | 0,66 | 80 |

La matriz de confusión muestra las clases reales por fila y las predicciones
por columna.

| Real / Predicha | Margarita | Diente de león | Rosa | Girasol | Tulipán |
| --- | ---: | ---: | ---: | ---: | ---: |
| Margarita | 53 | 2 | 4 | 2 | 2 |
| Diente de león | 7 | 74 | 2 | 3 | 4 |
| Rosa | 12 | 4 | 35 | 2 | 11 |
| Girasol | 2 | 5 | 2 | 60 | 1 |
| Tulipán | 4 | 8 | 14 | 6 | 48 |

Los girasoles obtuvieron el mejor F1 (0,84) y las rosas el menor (0,58).
El modelo clasificó 14 tulipanes como rosas y 11 rosas como tulipanes.
Estos 25 casos representan aproximadamente el 26 % de los 97 errores.
También clasificó 12 rosas como margaritas. Para la defensa queda seleccionar
fotos concretas de esos errores y examinar su encuadre, iluminación y aspecto.

La exactitud en prueba superó la de validación (70,65 %) en 2,92 puntos
porcentuales. Son medidas sobre dos particiones distintas del mismo dataset.

## Medición de tiempo en el Mac M4

El 14 de diciembre de 2026 se ejecutó una época por cada una de las cuatro
variantes, con un lote de 32, semilla 1337 y las mismas 2.933 fotos de
entrenamiento y 368 de validación. Ambas pasadas usaron Python 3.12.16,
TensorFlow 2.18.1 y Keras 3.16.0. La pasada GPU usó el complemento Metal 1.2.0
y se verificó una operación en GPU:0. En la pasada CPU se ocultó la GPU a TensorFlow.

| Dispositivo | Tiempo de reloj total | Variante seleccionada | Exactitud de validación |
| --- | ---: | --- | ---: |
| CPU | 134.15 s | referencia | 44.02% |
| GPU Apple M4 (Metal) | 69.62 s | aumento | 44.84% |

Metal redujo el tiempo de esta prueba un 48.1 %. Los tiempos
incluyen arranque, las cuatro variantes, validación y escritura de artefactos.
La medición inicial del alumno con TensorFlow 2.22 en CPU fue de 2:12,21, con
44,57 % de exactitud de validación para la variante con aumento.

Las curvas, historiales y registros están en `outputs/benchmark-m4/cpu` y
`outputs/benchmark-m4/gpu`. Se hizo una ejecución por dispositivo y no se usó
el conjunto de prueba. Estas cifras corresponden a una prueba inicial de
rendimiento. La comparación de modelos para la defensa requiere completar
el entrenamiento y evaluar el modelo elegido.
