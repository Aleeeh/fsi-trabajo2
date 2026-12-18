# Memoria de trabajo · Clasificación de flores con una CNN

## Objetivo y punto de partida

El objetivo es clasificar una fotografía según el tipo de flor que aparece.
Los cuadernos de la asignatura sirvieron de referencia: *Redes neuronales 7*
(lengua de signos) para la carga de imágenes con `ImageFolder`, el *data
augmentation* y el *early stopping*, y *Redes neuronales 9* para el bucle de
entrenamiento reutilizable. El proyecto está escrito en PyTorch, como pide el
enunciado. Para trabajar en local se separaron el reparto de datos, el
entrenamiento, la evaluación y la predicción en cuatro scripts, con las piezas
comunes (transformaciones y `crear_modelo()`) en `modelo.py`.

## Registro de progreso

| Hito | Evidencia | Estado |
| --- | --- | --- |
| Revisión del ejemplo y del enunciado | Cuadernos de la asignatura y requisitos descritos en el README | Hecho |
| Primer proyecto local en Keras | Commits `00ca429` y `8f3dd9c` | Sustituido por la versión en PyTorch |
| Preparación del conjunto de flores | `prepare_data.py`, recuento por partición | Hecho el 14 de diciembre de 2026 |
| Primera mejora: aumento como en clase, paciencia 10 y hasta 100 épocas | `train.py` | Hecho el 15 de diciembre de 2026 |
| Migración a PyTorch | `modelo.py`, `train.py`, `evaluate.py`, `predict.py` | Hecho el 16 de diciembre de 2026 |
| Entrenamiento y selección en PyTorch | `outputs/torch-mejora1/` | Referencia seleccionada con 71,74 % en validación |
| Evaluación final en PyTorch | Sección Prueba final | 75,20 % en prueba |
| Variantes de tasa de aprendizaje y dropout | `python train.py` con las cuatro configuraciones | Pendiente en PyTorch |
| Transfer learning y fine-tuning | Esquema de *Redes neuronales 9* | Pendiente |

Anotar la fecha y el cambio en cada nuevo hito, junto con el archivo o resultado
que permite comprobarlo. Si una variante empeora, conservar su resultado
y explicar qué se observó.

## Datos

Se usaron las fotos de [TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers). El reparto lo hace `prepare_data.py`. Se recorren las clases y los nombres de los JPG por orden alfabético. Se agrupan las copias idénticas por SHA-256, se barajan los grupos de cada clase con un único generador inicializado con la semilla 1337 y se asignan por orden usando los cortes redondeados del 80 % y 90 % del total de la clase. Así los archivos idénticos quedan en la misma partición y se cumplen los mínimos por clase.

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

## Diseño experimental

La CNN recibe imágenes RGB de 150 × 150 píxeles con valores entre 0 y 1. Tiene
tres bloques de convolución 3 × 3 (32, 64 y 128 filtros) con ReLU y
*max pooling*, una capa de *Global Average Pooling*, *dropout* y una capa lineal
de salida con una neurona por clase. La última capa no lleva softmax porque lo
aplica `nn.CrossEntropyLoss`.

| Variante | Aumento | Tasa de Adam | Dropout | Comparación |
| --- | --- | --- | --- | --- |
| Referencia | No | 0,001 | 0,25 | Establece el primer resultado |
| Aumento | Sí | 0,001 | 0,25 | Mide el efecto del aumento frente a la referencia |
| Tasa menor | Sí | 0,0003 | 0,25 | Mide el efecto de la tasa frente a la variante con aumento |
| Dropout mayor | Sí | 0,001 | 0,40 | Mide el efecto del dropout frente a la variante con aumento |

El aumento solo se aplica al conjunto de entrenamiento y usa las
transformaciones del cuaderno de clase: volteo horizontal, giros de hasta 15°,
zoom de ±10 % con `RandomAffine` y cambios de brillo y contraste de ±10 % con
`ColorJitter`. Como se aplican cada vez que se lee una imagen, en cada época la
red ve una versión distinta de cada foto. `outputs/<carpeta>/augmentation.png`
muestra tres fotos de entrenamiento junto a cuatro variantes aleatorias de cada
una.

Todas las variantes usan la semilla 1337, lotes de 32 imágenes, como máximo
100 épocas y *early stopping* con una paciencia de 10 épocas. Al parar se
recuperan los pesos de la época con mayor exactitud de validación. Se conserva
el modelo de la variante con mayor exactitud de validación; en caso de empate,
la primera que la alcanzó.

## Entropía cruzada

La última capa produce una puntuación (*logit*) por clase. `nn.CrossEntropyLoss`
les aplica softmax para convertirlas en probabilidades que suman 1 y, para una
foto cuya clase real es *c*, calcula la pérdida `-log(p[c])`. Si la red da
probabilidad 0,9 a la clase correcta, la pérdida es aproximadamente 0,105. Si
solo le da 0,1, sube a 2,303, y tiende a infinito cuando la probabilidad tiende
a 0. Al minimizar la media de estas pérdidas, el entrenamiento empuja hacia
arriba la probabilidad de la clase correcta y, como las probabilidades suman 1,
hacia abajo la de las demás.

A diferencia de la suma de diferencias al cuadrado, la penalización crece mucho
cuando la red se equivoca con mucha confianza. Además, combinada con softmax,
su gradiente respecto a cada *logit* es simplemente `p[i] - y[i]`: la diferencia
entre la probabilidad predicha y la real. El gradiente no se anula cuando la
predicción es muy mala, así que el aprendizaje no se frena en ese caso.

## Evolución de los resultados

| Paso | Cambio | Validación | Prueba |
| --- | --- | ---: | ---: |
| 0 · Keras, GPU del M4 | Primera versión: paciencia 5, máximo 30 épocas | 70,65 % | 73,57 % |
| 1 · Keras, CPU | Aumento como en clase, paciencia 10 y hasta 100 épocas | 75,82 % | 77,66 % |
| 1 · PyTorch, GPU del M4 (MPS) | Misma configuración que el paso anterior, en PyTorch | 71,74 % | 75,20 % |

En el paso 0, la referencia alcanzó su mejor época justo en el límite de 30
épocas: seguía aprendiendo cuando se cortó el entrenamiento. Dar más margen
(paso 1) la dejó converger, hasta la época 56 en Keras y la 53 en PyTorch.

Las tres filas no son comparables entre sí con exactitud. Cambian el framework,
el hardware y la inicialización de los pesos, y el reparto se regeneró con
`prepare_data.py` el 15 de diciembre. Los recuentos por clase coinciden con los
del reparto original, pero no se comprobó foto a foto. Las comparaciones válidas
son las de variantes entrenadas en la misma ejecución. El resto de la memoria
usa los resultados de PyTorch.

## Resultados de entrenamiento (PyTorch)

Entrenamiento del 16 de diciembre de 2026 en la GPU del Mac M4 (MPS) con
PyTorch 2.15.0 y torchvision 0.29.2. Los historiales, curvas y el modelo
seleccionado están en `outputs/torch-mejora1/`.

| Variante | Épocas ejecutadas | Mejor época | Exactitud de entrenamiento en la mejor época | Exactitud de validación en la mejor época |
| --- | ---: | ---: | ---: | ---: |
| Referencia | 63 | 53 | 74,67 % | 71,74 % |
| Aumento | 68 | 58 | 74,57 % | 71,74 % |

Las dos variantes empataron con 264 aciertos sobre 368 fotos de validación,
y se conservó la referencia por haber llegado antes. En esta ejecución el
aumento de datos no mejoró la exactitud de validación. Ambas pasaron de
alrededor del 43 % y el 40 % en la primera época al 71,74 %. Al detenerse, la
referencia tenía un 77,97 % en entrenamiento y un 71,20 % en validación; la
variante con aumento, un 76,85 % y un 67,39 %.

## Prueba final

Se evaluó la CNN de referencia seleccionada por validación. Acertó **276 de
367 fotos (75,20 %)**. El F1 macro fue **0,75**.

| Clase | Precisión | Recall | F1 | Fotos |
| --- | ---: | ---: | ---: | ---: |
| daisy | 0,73 | 0,83 | 0,78 | 63 |
| dandelion | 0,81 | 0,82 | 0,82 | 90 |
| roses | 0,57 | 0,66 | 0,61 | 64 |
| sunflowers | 0,84 | 0,89 | 0,86 | 70 |
| tulips | 0,81 | 0,57 | 0,67 | 80 |
| **accuracy** | | | 0,75 | 367 |
| **macro avg** | 0,75 | 0,75 | 0,75 | 367 |
| **weighted avg** | 0,76 | 0,75 | 0,75 | 367 |

La matriz de confusión muestra las clases reales por fila y las predicciones
por columna.

| Real / Predicha | daisy | dandelion | roses | sunflowers | tulips |
| --- | ---: | ---: | ---: | ---: | ---: |
| daisy | 52 | 3 | 5 | 1 | 2 |
| dandelion | 6 | 74 | 4 | 4 | 2 |
| roses | 8 | 4 | 42 | 3 | 7 |
| sunflowers | 2 | 4 | 2 | 62 | 0 |
| tulips | 3 | 6 | 21 | 4 | 46 |

Los girasoles obtuvieron el mejor F1 (0,86) y las rosas el menor (0,61).
El modelo clasificó 21 tulipanes como rosas y 7 rosas como tulipanes. Estos
28 casos son el 31 % de los 91 errores. También clasificó 8 rosas como
margaritas. Para la defensa queda seleccionar fotos concretas de esos errores
y examinar su encuadre, iluminación y aspecto.

La exactitud en prueba superó la de validación (71,74 %) en 3,46 puntos
porcentuales. Son medidas sobre dos particiones distintas del mismo dataset.
