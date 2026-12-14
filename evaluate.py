import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Evalúa la CNN en el conjunto de prueba.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    model = keras.models.load_model(args.output_dir / "model.keras")
    class_names = json.loads(
        (args.output_dir / "class_names.json").read_text(encoding="utf-8")
    )
    dataset = keras.utils.image_dataset_from_directory(
        args.data_dir / "test",
        class_names=class_names,
        image_size=model.input_shape[1:3],
        shuffle=False,
    )

    actual = []
    predicted = []
    for images, labels in dataset:
        actual.extend(labels.numpy())
        predicted.extend(np.argmax(model(images, training=False), axis=1))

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
