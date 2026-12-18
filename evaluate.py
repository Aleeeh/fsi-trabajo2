import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from modelo import crear_modelo, device, validation_transform

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Evalúa la CNN en el conjunto de prueba.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    class_names = json.loads(
        (args.output_dir / "class_names.json").read_text(encoding="utf-8")
    )
    model = crear_modelo(len(class_names))
    model.load_state_dict(torch.load(args.output_dir / "model.pth", map_location="cpu"))
    model.to(device).eval()

    dataset = datasets.ImageFolder(args.data_dir / "test", transform=validation_transform)
    if dataset.classes != class_names:
        parser.error("data/test debe tener las mismas carpetas de clase que el entrenamiento.")

    actual = []
    predicted = []
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=32):
            actual.extend(labels.tolist())
            predicted.extend(model(images.to(device)).argmax(dim=1).tolist())

    class_ids = list(range(len(class_names)))
    print(f"Exactitud en prueba: {accuracy_score(actual, predicted):.2%}")
    print(classification_report(
        actual, predicted, labels=class_ids, target_names=class_names,
        zero_division=0,
    ))
    print("Matriz de confusión (filas reales, columnas predichas)")
    print("Orden de las clases:", ", ".join(class_names))
    print(confusion_matrix(actual, predicted, labels=class_ids))


if __name__ == "__main__":
    main()
