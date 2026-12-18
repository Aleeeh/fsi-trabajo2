import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from modelo import crear_modelo, validation_transform

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Predice la clase de una foto de flor.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    class_names = json.loads(
        (args.output_dir / "class_names.json").read_text(encoding="utf-8")
    )
    model = crear_modelo(len(class_names))
    model.load_state_dict(torch.load(args.output_dir / "model.pth", map_location="cpu"))
    model.eval()

    image = validation_transform(Image.open(args.image).convert("RGB"))
    # El modelo espera un lote: añadimos una dimensión para tener 1x3x150x150.
    with torch.no_grad():
        probabilities = torch.softmax(model(image.unsqueeze(0)), dim=1)[0]
    index = int(probabilities.argmax())
    print(f"{class_names[index]} ({probabilities[index]:.1%})")


if __name__ == "__main__":
    main()
