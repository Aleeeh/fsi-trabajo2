# Clasificación de flores con una CNN

Proyecto base para entrenar y evaluar una CNN multiclase con TensorFlow y Keras.
Los scripts redimensionan las imágenes a 150 × 150 píxeles. El modelo
normaliza los valores de píxel dentro de la propia red.

## Entorno local

Desde la raíz del proyecto, en macOS con Apple Silicon:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

El proyecto usa TensorFlow 2.22. Para consultar las combinaciones de sistema y
Python disponibles, véase la [guía de instalación de TensorFlow](https://www.tensorflow.org/install/pip).

## Datos

Coloca las fotos etiquetadas en una carpeta por clase. Usa exactamente los
mismos nombres de clase en las tres particiones.

```text
data/
├── train/
│   ├── rosas/
│   └── tulipanes/
├── val/
│   ├── rosas/
│   └── tulipanes/
└── test/
    ├── rosas/
    └── tulipanes/
```

Como punto de partida, reparte aproximadamente el 80 %, 10 % y 10 % de cada
clase entre entrenamiento, validación y prueba. Mantén juntas las fotos
duplicadas o de la misma flor y guarda el reparto para repetir experimentos.
Si se permiten datos públicos, recomendamos [TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers).
El [archivo de fotos](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)
ya trae cinco carpetas etiquetadas. Descomprímelo y reparte cada carpeta por
separado entre las tres particiones, conservando el nombre original de la clase.

## Entrenar, evaluar y predecir

```bash
python train.py
python evaluate.py
python predict.py ruta/a/una_flor.jpg
```

Para probar el flujo rápidamente con tus datos, ejecuta `python train.py --epochs 1`.
El entrenamiento guarda el modelo y el orden de las clases en `outputs/`.
La evaluación usa `data/test/` y muestra exactitud, métricas por clase y la
matriz de confusión. Consulta `--help` en cada script para ver sus opciones.

## Experimentos de la práctica

El enunciado recomienda **4 a 7 clases** y pide al menos **20 imágenes de
entrenamiento y 5 de validación por clase**. Si recogéis fotos propias, variad
el fondo, la iluminación y el punto de vista. Reservad fotos adicionales para
prueba. [Enunciado de la práctica](https://raw.githubusercontent.com/cayetanoguerra/cayetanoguerra.github.io/master/ia/nbpy/redneuronal7.ipynb#L896-L910)

`train.py` compara una CNN de referencia, la misma CNN con aumento de datos y
dos variantes que cambian por separado la tasa de aprendizaje y el dropout.
Todas usan las mismas particiones. La [memoria de trabajo](MEMORIA.md)
describe qué comparar y cómo registrar las evidencias.

Cada configuración guarda `history.csv` y `accuracy.svg` en su carpeta bajo
`outputs/`. `experiments.json` registra los hiperparámetros, la mejor época y
la exactitud de validación. Se conserva el modelo con mayor exactitud de
validación. En caso de empate, se conserva la primera configuración que
alcanzó el máximo. Ejecutad `python evaluate.py` al final para medir el modelo
seleccionado en prueba.

## Entropía cruzada

La última capa usa softmax para asignar una probabilidad a cada clase. Para
una foto cuya clase real es *c*, la pérdida es `-log(p[c])`. Si la red da
probabilidad 0,9 a la clase correcta, la pérdida es aproximadamente 0,105.
Si solo le da 0,1, sube a 2,303. Al minimizar la media de esas pérdidas, el
entrenamiento favorece asignar más probabilidad a las clases correctas y
penaliza especialmente las predicciones incorrectas hechas con mucha
confianza. La variante *sparse* recibe cada etiqueta como un índice entero.

## GPU mediante Metal en Apple Silicon

El entorno opcional `.venv-metal` de este proyecto usa Python 3.12 y las
versiones de [requirements-metal.txt](requirements-metal.txt). Para crearlo en
otro Mac con Python 3.12 disponible:

```bash
python3.12 -m venv .venv-metal
.venv-metal/bin/python -m pip install -r requirements-metal.txt
.venv-metal/bin/python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
```

Si aparece `GPU:0`, puedes entrenar con ese entorno. Usa una carpeta de
resultados propia para conservar las ejecuciones anteriores.

```bash
.venv-metal/bin/python train.py --output-dir outputs/entrenamiento-metal
```
