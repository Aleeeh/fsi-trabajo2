"""Clasifica una imagen con la arquitectura y el orden de clases guardados."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from modelo import device, restore
from exp_comun import selected


@torch.inference_mode()
def predict_image(im, loaded):
    """Reutiliza el modelo ya cargado en sesiones con varias imágenes."""
    model, tf, meta = loaded
    tensor = tf(im.convert("RGB")).unsqueeze(0)
    probabilities = model(tensor.to(device)).softmax(dim=1)[0].tolist()
    return sorted(zip(meta["classes"], probabilities), key=lambda x: -x[1])


def predict(image, path):
    loaded = restore(path)
    with Image.open(image) as im:
        return predict_image(im, loaded)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--root", type=Path, help="Selección local alternativa al cierre global")
    group.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    for label, probability in predict(args.image, args.checkpoint or selected(args.root)):
        print(f"{label}: {probability:.2%}")
