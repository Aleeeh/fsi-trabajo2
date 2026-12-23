"""FSI · Carlos Kilian Ortiz Viera y Alejandro Bolaños Briganty.

Clasificador de cinco flores con PyTorch. Desde la carpeta del proyecto:
    python clasificador.py demo/ejemplos/daisy.jpg

Sin argumentos clasifica el primer ejemplo incluido. Para revisar el conjunto
completo sin inferencia se puede usar python clasificador.py --verificar-datos.
El recorrido de los ensayos y las curvas se encuentra en Defensa.ipynb.
"""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch

from exp_comun import global_checkpoint
from modelo import device, restore
from prepare_data import sha256, verify

ROOT = Path(__file__).resolve().parent
NOMBRES = {"daisy": "Margarita", "dandelion": "Diente de león", "roses": "Rosa",
           "sunflowers": "Girasol", "tulips": "Tulipán"}


@torch.inference_mode()
def clasificar(foto):
    # 1. Comprobamos la huella del archivo elegido antes de abrir la prueba.
    # La arquitectura y el orden de las etiquetas se recuperan con los pesos.
    # T5 es una ResNet18 con cinco salidas. En train.py se entrenó primero
    # la cabeza y después se ajustó también el último bloque residual.
    modelo, transformar, meta = restore(global_checkpoint())
    modelo.eval()

    # 2. Igual que en validación, usamos RGB, 224 x 224 y normalización de
    # ImageNet. No aplicamos aquí los giros o volteos aleatorios de train.
    with Image.open(foto) as im:
        tensor = transformar(ImageOps.exif_transpose(im).convert("RGB"))

    # 3. unsqueeze añade el eje de lote. El resultado tiene forma [1, 5].
    # Softmax normaliza los cinco logits. La confianza solo compara estas
    # clases, por lo que también habrá una ganadora si la foto no es una flor.
    logits = modelo(tensor.unsqueeze(0).to(device))
    probabilidades = logits.softmax(dim=1)[0].cpu().tolist()
    pares = zip(meta["classes"], probabilidades)
    return sorted(pares, key=lambda par: par[1], reverse=True)


def verificar_datos(carpeta):
    # Comprobación documental sin pasar imágenes por el clasificador.
    # Se contrastan las rutas y SHA-256 de los tres subconjuntos con el cierre.
    cierre = json.loads((ROOT / "informe/cierre/seleccion_global.json").read_text(encoding="utf-8"))
    info = verify(carpeta, ("train", "val", "test"))
    if info["manifest"] != cierre["manifest"]:
        raise ValueError("El reparto difiere del utilizado en la práctica")
    with (carpeta / "manifest.csv").open(encoding="utf-8-sig") as f:
        filas = list(csv.DictReader(f))
    for fila in filas:
        if fila["split"] in ("duplicate", "conflict"):
            ruta = carpeta / "excluidas" / fila["split"] / fila["file"]
            if sha256(ruta) != fila["sha256"]:
                raise ValueError(f"Fotografía excluida modificada: {ruta}")
    print("Reparto y archivos verificados", dict(Counter(r["split"] for r in filas)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opciones = parser.add_mutually_exclusive_group()
    opciones.add_argument("foto", nargs="?", type=Path)
    opciones.add_argument("--verificar-datos", nargs="?", type=Path, const=ROOT.parent / "FSI-Dataset")
    args = parser.parse_args()
    if args.verificar_datos:
        verificar_datos(args.verificar_datos)
    else:
        for etiqueta, valor in clasificar(args.foto or ROOT / "demo/ejemplos/daisy.jpg"):
            print(f"{NOMBRES[etiqueta]:16} {valor:.2%}")
