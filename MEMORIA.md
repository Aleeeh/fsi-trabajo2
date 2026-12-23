# Memoria de trabajo · Clasificación de flores con una CNN

La [memoria actual en PDF](memoria-latex/main.pdf) y sus [fuentes LaTeX](memoria-latex/main.tex) incluyen las tres rondas. Se eligió T5, semilla 1337, con el test aún reservado. El texto inferior conserva el histórico.

## Resultados v2 de validación

El [informe de los 27 entrenamientos](informe/v2/README.md) recoge las curvas, errores y comparaciones sobre el reparto interno corregido. La CNN con aumento obtuvo 83,65 ± 1,61 % y ResNet18 con ajuste parcial y aumento, 95,34 ± 0,27 %. Las cifras son medias de validación. Aún no se ha evaluado el test v2.

## Revisión del protocolo histórico

Los resultados que siguen corresponden al [PR original](https://github.com/Aleeeh/fsi-trabajo2/tree/0cc9ad3).
Las rutas y órdenes antiguas se conservan como registro histórico. Para repetir
el proyecto con el código actual se debe seguir [ROADMAP.md](ROADMAP.md).

La comprobación local encontró dos repartos de 3.670 y 3.668 imágenes.
Solo 42 de las 367 rutas de prueba coincidían. En el reparto GPU había al menos
cuatro escenas compartidas entre entrenamiento y prueba y dos entre entrenamiento
y validación, pese a que no se repetía ningún archivo idéntico entre particiones.
Además se calcularon métricas de prueba en fases intermedias. Las cifras históricas
son exploratorias. Se eligieron los pesos por validación, pero el test ya se conoce.

La rama nueva descarta dos etiquetas contradictorias y 16 copias redundantes.
El manifiesto contiene 2.922 imágenes de entrenamiento, 365 de validación y 365
de prueba interna. Las ejecuciones breves de verificación no estiman rendimiento.
Quedan pendientes la prueba interna y el informe final. Si se usan
fotos externas, se debe documentar su procedencia y el nuevo reparto.

---

## Histórico hasta el commit 0cc9ad3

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
| Entrenamiento y selección en PyTorch (v1 y v2) | `outputs/torch-mejora1/` | Referencia seleccionada con 71,74 % en validación y 75,20 % en prueba |
| v3: tasa de aprendizaje y dropout sobre la referencia | `outputs/torch-v3/` | Hecho el 18 de diciembre de 2026. Dropout 0,40 seleccionado con 72,01 % en validación |
| Transfer learning con ResNet18 | `transfer.py`, `informe/transfer/` | Hecho el 18 de diciembre de 2026. T2 (fine-tuning de layer4) seleccionado con 94,02 % en validación y 91,83 % en prueba |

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

| Paso | Variante | Aumento | Tasa de Adam | Dropout | Comparación |
| --- | --- | --- | --- | --- | --- |
| v1 | Referencia | No | 0,001 | 0,25 | Establece el primer resultado |
| v2 | Aumento | Sí | 0,001 | 0,25 | Mide el efecto del aumento frente a la referencia |
| v3 | Tasa menor | No | 0,0003 | 0,25 | Mide el efecto de la tasa frente a la referencia |
| v3 | Dropout mayor | No | 0,001 | 0,40 | Mide el efecto del dropout frente a la referencia |

Las variantes de v3 parten de la referencia, sin aumento, porque era la mejor
versión anterior: el aumento no la había superado en validación.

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
| 3 · PyTorch, GPU del M4 (MPS) | Dropout de 0,25 a 0,40 sobre la referencia | 72,01 % | 74,66 % |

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

Entrenamiento del 18 de diciembre de 2026 en la GPU del Mac M4 (MPS) con
PyTorch 2.15.0 y torchvision 0.29.2. Las cuatro variantes se entrenaron en la
misma ejecución. Los historiales, curvas y el modelo seleccionado están en
`outputs/torch-v3/`.

| Paso | Variante | Épocas ejecutadas | Mejor época | Exactitud de entrenamiento en la mejor época | Exactitud de validación en la mejor época |
| --- | --- | ---: | ---: | ---: | ---: |
| v1 | Referencia | 63 | 53 | 74,67 % | 71,74 % |
| v2 | Aumento | 68 | 58 | 74,57 % | 71,74 % |
| v3 | Tasa menor (0,0003) | 43 | 33 | 64,13 % | 63,04 % |
| v3 | Dropout mayor (0,40) | 63 | 53 | 73,99 % | **72,01 %** |

La referencia y la variante con aumento dieron exactamente los mismos valores
que en la ejecución del 16 de diciembre (`outputs/torch-mejora1/`): con la
semilla fija, el entrenamiento es reproducible en este equipo.

- **v2, aumento:** empató con la referencia (264 aciertos sobre 368 fotos de
  validación). En esta configuración no mejoró la exactitud.
- **v3, tasa menor:** quedó 8,70 puntos por debajo. Aprende más despacio y
  la parada temprana la detuvo en la época 43, cuando su exactitud de
  entrenamiento aún era del 65,60 %. Con esta paciencia, la tasa de 0,0003
  no le da tiempo a converger.
- **v3, dropout mayor:** fue la mejor en validación, con 265 aciertos. Es
  solo una foto más que la referencia, una diferencia demasiado pequeña para
  atribuirla con seguridad al cambio de dropout.

Se seleccionó la variante con dropout 0,40 por tener la mayor exactitud de
validación.

## Prueba final

Se evaluó la CNN con dropout 0,40 seleccionada por validación. Acertó **274 de
367 fotos (74,66 %)**. El F1 macro fue **0,74**. La referencia, evaluada el 16
de diciembre, acertó 276 (75,20 %): en prueba, el modelo seleccionado queda dos
fotos por debajo. Esto indica que la mejora de v3 en validación está dentro
del margen de variación entre particiones.

| Clase | Precisión | Recall | F1 | Fotos |
| --- | ---: | ---: | ---: | ---: |
| daisy | 0,80 | 0,76 | 0,78 | 63 |
| dandelion | 0,82 | 0,79 | 0,80 | 90 |
| roses | 0,59 | 0,69 | 0,63 | 64 |
| sunflowers | 0,73 | 0,89 | 0,80 | 70 |
| tulips | 0,82 | 0,61 | 0,70 | 80 |
| **accuracy** | | | 0,75 | 367 |
| **macro avg** | 0,75 | 0,75 | 0,74 | 367 |
| **weighted avg** | 0,76 | 0,75 | 0,75 | 367 |

La matriz de confusión muestra las clases reales por fila y las predicciones
por columna.

| Real / Predicha | daisy | dandelion | roses | sunflowers | tulips |
| --- | ---: | ---: | ---: | ---: | ---: |
| daisy | 48 | 3 | 8 | 4 | 0 |
| dandelion | 3 | 71 | 5 | 7 | 4 |
| roses | 5 | 3 | 44 | 5 | 7 |
| sunflowers | 2 | 4 | 2 | 62 | 0 |
| tulips | 2 | 6 | 16 | 7 | 49 |

Los dientes de león y los girasoles obtuvieron el mejor F1 (0,80) y las rosas
el menor (0,63). El modelo clasificó 16 tulipanes como rosas y 7 rosas como
tulipanes. Estos 23 casos son el 25 % de los 93 errores. Para la defensa queda
seleccionar fotos concretas de esos errores y examinar su encuadre, iluminación
y aspecto.

La exactitud en prueba superó la de validación (72,01 %) en 2,65 puntos
porcentuales. Son medidas sobre dos particiones distintas del mismo dataset.

## Transfer learning (ResNet18)

Se probó una ResNet18 preentrenada en ImageNet, con `transfer.py`, sobre el
mismo reparto y la misma semilla (1337) que la CNN propia. Todos los
experimentos usan entradas de 224 × 224 con la normalización de ImageNet,
Adam, lotes de 32 y paciencia 10 (máximo 30 épocas). Se entrenaron en una CPU
de 4 núcleos. Las curvas, las matrices de confusión y las métricas de cada
experimento están en `informe/transfer/`.

### Diseño

| Experimento | Qué se entrena | Tasa de aprendizaje | Aumento | Parte de |
| --- | --- | --- | --- | --- |
| T1 extractor | Solo `fc` | 1e-3 | No | |
| T2 fine-tuning layer4 | `layer4` y `fc` | 1e-4 en layer4, 1e-3 en fc | No | T1 |
| T3 extractor con aumento | Solo `fc` | 1e-3 | Sí | |
| T3b fine-tuning con aumento | `layer4` y `fc` | 1e-4 en layer4, 1e-3 en fc | Sí | T3 |

Las capas de normalización por lotes congeladas se mantienen en modo `eval`,
también al descongelar `layer4`. T2 y T3b parten del mejor modelo de T1 y T3.

### Resultados

| Experimento | Épocas | Mejor época | Exactitud de entrenamiento | Exactitud de validación | Pérdida de validación | Tiempo (s) | Parámetros entrenables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 extractor | 17 | 7 | 92,50 % | 90,49 % | 0,3032 | 794,0 | 2.565 |
| T2 fine-tuning layer4 | 21 | 11 | 99,80 % | **94,02 %** | 0,2021 | 1.235,7 | 8.391.173 |
| T3 extractor con aumento | 17 | 7 | 89,60 % | 88,86 % | 0,3349 | 740,8 | 2.565 |
| T3b fine-tuning con aumento | 15 | 5 | 95,87 % | 93,48 % | 0,2424 | 811,7 | 8.391.173 |

Se seleccionó T2 por tener la mayor exactitud de validación y se evaluó en
prueba: acertó el **91,83 %** de las 367 fotos.

| Clase | Precisión | Recall | F1 | Fotos |
| --- | ---: | ---: | ---: | ---: |
| daisy | 0,8971 | 0,9683 | 0,9313 | 63 |
| dandelion | 0,9663 | 0,9556 | 0,9609 | 90 |
| roses | 0,8710 | 0,8438 | 0,8571 | 64 |
| sunflowers | 0,9306 | 0,9571 | 0,9437 | 70 |
| tulips | 0,9079 | 0,8625 | 0,8846 | 80 |
| **accuracy** | | | 0,9183 | 367 |
| **macro avg** | 0,9146 | 0,9174 | 0,9155 | 367 |
| **weighted avg** | 0,9182 | 0,9183 | 0,9178 | 367 |

### Comparativa

- **CNN propia frente a ResNet18:** 74,66 % en prueba frente a 91,83 %, una
  mejora de 17,17 puntos.
- **Sobreajuste:** T2 llega al 99,8 % de exactitud de entrenamiento, pero su
  validación sigue siendo la mejor.
- **Aumento de datos:** bajó la validación en T3 (88,86 %) frente a T1
  (90,49 %) y en T3b (93,48 %) frente a T2 (94,02 %). No ayudó aquí.
- **Clases confundidas:** roses y tulips tienen el menor F1 (0,8571 y 0,8846).
  En la matriz de prueba, 6 rosas se predijeron como tulipanes y 7 tulipanes
  como rosas.

Es una sola ejecución con una sola semilla, así que las diferencias pequeñas,
como la de T2 frente a T3b (0,54 puntos en validación), pueden ser ruido. El
salto frente a la CNN propia es mucho mayor que ese margen. Los resultados
están también en el diario de experimentos (Claude Doc).

## Repetición en GPU, semillas y mejora de la CNN propia (19-12-2026)

El primer transfer learning se registró en CPU. Esta parte se repitió y se amplió en una
NVIDIA RTX 4070, y cada log comprueba que el dispositivo es `cuda` (los
scripts nuevos se detienen si no lo es). Los resultados están en
`informe/transfer_gpu/`, `informe/gpu_semillas/` e `informe/cnn_mejoras/`.

### Entorno y cambios de código (y por qué)

- **Entorno:** venv nuevo con `torch 2.6.0+cu124` y `torchvision 0.21.0+cu124`
  (en este PC no había torch instalado; el entrenamiento anterior se hizo en
  CPU). Motivo: una época de ResNet18 pasa de decenas de
  segundos a 3-4 s; el transfer learning completo tarda 346 s en vez de unos
  3.580 s.
- **Reparto regenerado:** el `data/` local venía de un reparto antiguo de 3670
  fotos (train 2936, val 367, test 367). Se regeneró con `prepare_data.py`
  desde `flower_photos.tgz`, que excluye la foto duplicada con etiquetas
  contradictorias: 2933 / 368 / 367, igual que en la sección *Datos*.
- **`--seed` en `train.py` y `transfer.py`** (por defecto 1337, así que el
  comportamiento no cambia): hace falta para repetir con 3 semillas.
- **`crear_modelo_v2` en `modelo.py`:** CNN con dropout, BatchNorm opcional y
  número de bloques y filtros configurables. `crear_modelo` no se toca.
- **Scripts nuevos:** `exp_comun.py` (entrenar, guardar y exigir CUDA),
  `semillas.py` (paso 1) y `cnn_mejoras.py` (paso 2); `add_motivos.py` escribe
  la columna `motivo` de los `resumen.csv`.
- **Herramienta:** los comandos y los logs se lanzaron con `fastsh` (servidor
  MCP de shell que recorta la salida para gastar menos tokens). No afecta a los
  resultados.

### Repetición del transfer learning en GPU (semilla 1337)

Comando: `python transfer.py --report-dir informe/transfer_gpu --output-dir outputs/transfer_gpu`

| Experimento | Épocas | Mejor época | Val | Tiempo (s) |
| --- | ---: | ---: | ---: | ---: |
| T1 extractor | 17 | 7 | 90,49 % | 99,5 |
| T2 fine-tuning layer4 | 15 | 5 | 92,93 % | 62,3 |
| T3 extractor con aumento | 17 | 7 | 88,86 % | 70,8 |
| T3b fine-tuning con aumento | 30 | 24 | 93,48 % | 113,8 |

Los extractores (T1 y T3) dan exactamente la validación de la CPU. El
ajuste parcial sí varía. T2 baja de 94,02 % a 92,93 % y T3b pasa de 15 a 30 épocas.
En GPU se eligió T3b por dos aciertos más que T2 en validación. La comparación
entre entornos no permite aislar la influencia del hardware, las versiones o el
reparto. Esto motivó repetir con varias semillas dentro del mismo entorno.

### Paso 1: tres semillas

Motivo: una sola ejecución no permite saber si las diferencias son reales. Se
repitieron con las semillas 1337, 1338 y 1339 la CNN base (dropout 0,40, lr
1e-3, sin aumento, hasta 100 épocas) y el fine-tuning de ResNet18 sin aumento
(T2) y con aumento (T3b), con la configuración de `transfer.py`. Solo cambia la
semilla de entrenamiento. La selección es siempre por validación y el test solo
se informa. Duración: 1.589 s.

Comando: `python semillas.py` (sale en `informe/gpu_semillas/`)

| Modelo | Val (media ± desv.) | Test (media ± desv.) |
| --- | ---: | ---: |
| CNN base | 72,74 % ± 5,54 | 75,57 % ± 3,87 |
| ResNet18 T2 (sin aumento) | 93,21 % ± 0,27 | 93,55 % ± 0,42 |
| ResNet18 T3b (con aumento) | 93,12 % ± 0,63 | 92,28 % ± 2,06 |

La desviación es la muestral (n = 3). Resultados por semilla en
`por_semilla.csv`; figura: `informe/gpu_semillas/barras_semillas.png`.

- La **CNN propia varía mucho** entre semillas (val de 67,9 % a 78,8 %). Con ese
  ruido, una sola ejecución no sirve para comparar variantes que difieren 2-3
  puntos.
- **ResNet18 T2 es muy estable** (desviación de 0,27 puntos en val).
- **El aumento probado no mostró una mejora consistente:** T3b no supera a T2 (val -0,1 puntos, test -1,3) y
  añade variabilidad (un test de 89,92 % con la semilla 1338). Con solo 3
  semillas no se puede afirmar que la diferencia sea significativa, pero no
  hay evidencia de que ayude.

### Paso 2: mejorar la CNN propia

Motivo: la CNN de la memoria tiene train y val casi iguales (74 % y 72 %), es
decir, se queda corta y no sobreajusta. Se prueba un factor cada vez (semilla
1337, sin aumento salvo que se indique); la prueba se adopta solo si supera la
validación de la mejor vigente y si no, se descarta. Duración: 1.597 s.

Comando: `python cnn_mejoras.py` (sale en `informe/cnn_mejoras/`)

| Prueba | Cambio | Val | Train | Decisión |
| --- | --- | ---: | ---: | --- |
| referencia | dropout 0,40, 32/64/128, lr 1e-3 | 75,00 % | 78,01 % | punto de partida |
| E_bn | + BatchNorm | 73,37 % | 76,27 % | descartada |
| E_f | doble de filtros (64/128/256) | 78,53 % | 85,41 % | **adoptada** |
| E_b4 | + cuarto bloque (256) | 81,52 % | 92,91 % | **adoptada** |
| E_lr3e-3 | lr 3e-3 | 76,09 % | 84,96 % | descartada |
| E_lr3e-4 | lr 3e-4 | 79,08 % | 85,00 % | descartada |
| E_do02 | dropout 0,2 | 83,97 % | 96,90 % | **adoptada** |
| E_do05 | dropout 0,5 | 81,25 % | 96,69 % | descartada |
| E_aug | + aumento de datos | 81,79 % | 87,96 % | descartada |

El motivo de cada prueba y la conclusión están en la columna `motivo` de
`informe/cnn_mejoras/resumen.csv`. Figura: `informe/cnn_mejoras/comparacion_validacion.png`.

**Mejor CNN propia: E_do02** (4 bloques 64/128/256/256, dropout 0,2, lr 1e-3,
sin aumento; 962.181 parámetros). Se evaluó una sola vez en test: **81,74 %**
(367 fotos), frente al 74,66 % de la CNN de la memoria. Matriz:
`informe/cnn_mejoras/mejor_test_matriz.png`; informe por clase en
`mejor_test_report.txt` (el menor F1 es roses, 0,6772).

| Clase | Precisión | Recall | F1 | Fotos |
| --- | ---: | ---: | ---: | ---: |
| daisy | 0,8056 | 0,9206 | 0,8593 | 63 |
| dandelion | 0,8851 | 0,8556 | 0,8701 | 90 |
| roses | 0,6825 | 0,6719 | 0,6772 | 64 |
| sunflowers | 0,8732 | 0,8857 | 0,8794 | 70 |
| tulips | 0,8108 | 0,7500 | 0,7792 | 80 |

**Limitaciones.** La búsqueda es voraz y con una sola semilla. Como la CNN
varía ±5,5 puntos entre semillas (paso 1), BatchNorm (-1,6 puntos) y las
mejoras de lr o dropout de 2-3 puntos están dentro de ese ruido; las dos
mejoras mayores (filtros y cuarto bloque, +3,5 y +3,0) y el avance acumulado
(+9 puntos de val) son más difíciles de explicar solo por azar, pero habría que
repetirlas con 3 semillas para confirmarlo. Aun mejorada, la CNN propia queda
unos 11 puntos por debajo del transfer learning (92-94 %).

### Mejor CNN propia con 3 semillas

Motivo: en el paso 2, E_do02 se evaluó con una sola semilla (val 83,97 %, test
81,74 %). Como la CNN base varió ±5,5 puntos entre semillas, hacía falta
repetirla para saber si esa mejora era real o ruido de una sola ejecución. Se
ejecutó a mano en la terminal, con la misma configuración (4 bloques
64/128/256/256, dropout 0,2, lr 1e-3, sin aumento, paciencia 10, máx. 100
épocas) y selección por validación.

Comando: `python -u semillas_cnn_mejor.py --seeds 1337 1338 1339`
(resultados en `informe/cnn_mejor_semillas/`; figura `barras_semillas.png`)

| Semilla | Mejor época | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: |
| 1337 | 43 | 92,84 % | 83,15 % | 77,66 % |
| 1338 | 44 | 93,18 % | 80,98 % | 79,84 % |
| 1339 | 40 | 92,47 % | 80,98 % | 82,29 % |
| **Media ± desv.** | | | **81,70 ± 1,26 %** | **79,93 ± 2,32 %** |

La desviación es la muestral (n = 3). Las cifras salen de `por_semilla.csv` y
`resumen.csv`.

- **No se reproduce exactamente el paso 2:** con la misma semilla 1337 la
  validación fue 83,15 % (antes 83,97 %) y el test 77,66 % (antes 81,74 %). Es
  compatible con variaciones de ejecución en GPU. No se aisló la causa.
- **Mejora no concluyente:** frente a la CNN base (test 75,57 ± 3,87 % con 3
  semillas) la media sube unos 4,4 puntos, pero con desviaciones de 2-4 puntos y
  solo 3 semillas no se puede asegurar que sea significativa. La cifra de 81,74 %
  del paso 2 quedó por debajo del 82,29 % de la semilla 1339. Lo
  representativo es ~80 %.
- **Sigue sobreajustando:** train ~92-93 % frente a val ~81-83 %. La brecha
  se redujo de 12,93 a 6,17 puntos al aplicar aumento en el paso 2, sin mejorar
  la validación. Las imágenes aumentadas también cambian la dificultad del entrenamiento.
- **Frente a ResNet18:** la CNN propia queda a unos 13 puntos de ResNet18 T2
  (test 93,55 ± 0,42 %).
