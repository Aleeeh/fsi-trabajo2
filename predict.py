"""Clasifica una imagen con la arquitectura y el orden de clases guardados."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from modelo import device, restore
from exp_comun import SERIES, selected


@torch.inference_mode()
def predict(image, path):
    model, tf, meta = restore(path)
    with Image.open(image) as im:
        tensor = tf(im.convert("RGB")).unsqueeze(0)
    probabilities = model(tensor.to(device)).softmax(dim=1)[0].tolist()
    return sorted(zip(meta["classes"], probabilities), key=lambda x: -x[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--root", type=Path, default=SERIES)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    for label, probability in predict(args.image, args.checkpoint or selected(args.root)):
        print(f"{label}: {probability:.2%}")
