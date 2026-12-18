# Clasificación de flores con una CNN

Proyecto para entrenar y evaluar una CNN multiclase con PyTorch, siguiendo
el esquema de los cuadernos de la asignatura: `ImageFolder`, transformaciones
de `torchvision.transforms.v2`, una función `crear_modelo()` y un bucle de
entrenamiento propio con *early stopping*. Las imágenes se redimensionan a
150 × 150 píxeles y sus valores se escalan entre 0 y 1.

## Entorno local

Desde la raíz del proyecto, en macOS con Apple Silicon:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

El proyecto usa PyTorch 2.15 y torchvision 0.29. Para otras combinaciones de
sistema y Python, véase la [guía de instalación de PyTorch](https://pytorch.org/get-started/locally/).

Los scripts eligen el dispositivo como en clase: CUDA si hay una GPU de
NVIDIA, MPS en un Mac con Apple Silicon y, si no, la CPU. En un Mac no hace
falta instalar nada más para usar la GPU.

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
ya trae cinco carpetas etiquetadas. `prepare_data.py` hace el reparto 80/10/10
descrito en la [memoria](MEMORIA.md):

```bash
mkdir -p downloads
curl -L -o downloads/flower_photos.tgz https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
tar -xzf downloads/flower_photos.tgz -C downloads
python prepare_data.py downloads/flower_photos
```

## Entrenar, evaluar y predecir

```bash
python train.py
python evaluate.py
python predict.py ruta/a/una_flor.jpg
```

Para probar el flujo rápidamente con tus datos, ejecuta `python train.py --epochs 1`.
El entrenamiento guarda los pesos del modelo (`model.pth`) y el orden de las
clases en `outputs/`. Con `--experiments referencia aumento` se entrenan solo
las configuraciones indicadas.
La evaluación usa `data/test/` y muestra exactitud, métricas por clase y la
matriz de confusión. Consulta `--help` en cada script para ver sus opciones.

## Transfer learning con ResNet18

`transfer.py` entrena una ResNet18 preentrenada en ImageNet con cuatro
experimentos: extractor de características (T1), fine-tuning de `layer4` (T2) y
las mismas dos variantes con aumento de datos (T3 y T3b). Usa el reparto de
`data/` y escribe curvas, matrices de confusión y métricas en
`informe/transfer/`. Evalúa en prueba el mejor experimento por validación.

```bash
python transfer.py
python transfer.py --experiments T1_extractor T2_finetuning_layer4
```

Las opciones principales son `--epochs` (30 por defecto), `--batch-size` (32) y
`--no-test`. T2 y T3b parten del modelo guardado por T1 y T3, así que estos
deben ejecutarse antes. Los resultados están en la [memoria](MEMORIA.md).

## Experimentos de la práctica

El enunciado recomienda **4 a 7 clases** y pide al menos **20 imágenes de
entrenamiento y 5 de validación por clase**. Si recogéis fotos propias, variad
el fondo, la iluminación y el punto de vista. Reservad fotos adicionales para
prueba. [Enunciado de la práctica](https://raw.githubusercontent.com/cayetanoguerra/cayetanoguerra.github.io/master/ia/nbpy/redneuronal7.ipynb#L896-L910)

`train.py` compara una CNN de referencia, la misma CNN con aumento de datos y
dos variantes que cambian por separado la tasa de aprendizaje y el dropout.
Todas usan las mismas particiones. La [memoria de trabajo](MEMORIA.md)
describe qué comparar y cómo registrar las evidencias.

Cada configuración guarda `history.csv` y `accuracy.png` en su carpeta bajo
`outputs/`. `augmentation.png` muestra fotos de entrenamiento junto a cuatro
variantes aleatorias generadas por el *data augmentation*. `experiments.json` registra los hiperparámetros, la mejor época y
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
confianza. En PyTorch, `nn.CrossEntropyLoss` recibe las salidas de la red sin
softmax (los *logits*) y la etiqueta como índice de clase, y aplica el softmax
internamente. Por eso la última capa de `crear_modelo()` no lo lleva.
