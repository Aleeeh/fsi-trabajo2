import argparse
from collections import Counter
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (150, 150)
SEED = 1337
PATIENCE = 10
EXPERIMENTS = (
    ("referencia", 0.001, 0.25, False),
    ("aumento", 0.001, 0.25, True),
    ("adam_0003", 0.0003, 0.25, True),
    ("dropout_04", 0.001, 0.40, True),
)


def augmentation_layers():
    # Mismas transformaciones que el cuaderno de clase: giro de hasta 15°,
    # zoom de ±10 % y cambios suaves de brillo y contraste (ColorJitter).
    return [
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(15 / 360, seed=SEED + 1),
        layers.RandomZoom(0.1, seed=SEED + 2),
        layers.RandomBrightness(0.1, seed=SEED + 3),
        layers.RandomContrast(0.1, seed=SEED + 4),
    ]


def save_augmentation_examples(dataset, class_names, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    augment = keras.Sequential(augmentation_layers())
    images, labels = next(iter(dataset.unbatch().batch(3)))
    figure, axes = plt.subplots(3, 5, figsize=(12, 7.5))
    for row in range(3):
        image = images[row:row + 1]
        for column in range(5):
            shown = image if column == 0 else augment(image, training=True)
            axes[row, column].imshow(tf.clip_by_value(shown[0], 0, 255).numpy().astype("uint8"))
            axes[row, column].axis("off")
        axes[row, 0].set_title(f"Original ({class_names[int(labels[row])]})")
    figure.suptitle("Data augmentation: la foto original y cuatro variantes aleatorias")
    figure.tight_layout()
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def build_model(class_count, dropout, augment):
    preprocessing = [keras.Input(shape=(*IMAGE_SIZE, 3))]
    if augment:
        preprocessing.extend(augmentation_layers())

    return keras.Sequential([
        *preprocessing,
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(dropout),
        layers.Dense(class_count, activation="softmax"),
    ])


def check_image_counts(dataset, directory, class_names, minimum, parser):
    root = directory.resolve()
    counts = Counter(Path(path).resolve().relative_to(root).parts[0]
                     for path in dataset.file_paths)
    print(f"{directory.name}: " + ", ".join(
        f"{name}={counts[name]}" for name in class_names
    ))
    insufficient = [name for name in class_names if counts[name] < minimum]
    if insufficient:
        parser.error(
            f"{directory} requiere al menos {minimum} imágenes por clase. "
            f"Faltan imágenes en: {', '.join(insufficient)}."
        )


def save_accuracy_plot(history, destination):
    epochs = len(history["accuracy"])
    step = 560 / max(epochs - 1, 1)
    series = []
    for metric, color in (("accuracy", "#175db3"), ("val_accuracy", "#bd471c")):
        points = " ".join(
            f"{60 + i * step:.1f},{310 - value * 260:.1f}"
            for i, value in enumerate(history[metric])
        )
        series.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        if epochs == 1:
            x, y = points.split(",")
            series.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')

    destination.write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="660" height="370"
 role="img" aria-label="Exactitud por época en entrenamiento y validación">
<rect width="100%" height="100%" fill="white"/>
<g font-family="sans-serif" font-size="14">
<text x="60" y="26" fill="#175db3">Entrenamiento</text>
<text x="190" y="26" fill="#bd471c">Validación</text>
<path d="M60 50 V310 H620" fill="none" stroke="#333"/>
<path d="M60 50 H620 M60 180 H620" fill="none" stroke="#ddd"/>
<text x="14" y="55">100%</text><text x="22" y="185">50%</text><text x="30" y="315">0%</text>
<text x="56" y="332">1</text><text x="300" y="352">Época</text>
"""
        + (f'<text x="610" y="332">{epochs}</text>' if epochs > 1 else "")
        + "".join(series) + "</g></svg>\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description="Compara cuatro configuraciones de CNN.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--experiments", nargs="+", choices=[e[0] for e in EXPERIMENTS],
        help="Configuraciones que se entrenan (por defecto, todas).",
    )
    args = parser.parse_args()
    experiments = [e for e in EXPERIMENTS
                   if args.experiments is None or e[0] in args.experiments]
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs y --batch-size deben ser positivos.")

    train_dir = args.data_dir / "train"
    validation_dir = args.data_dir / "val"
    dataset_options = dict(image_size=IMAGE_SIZE, batch_size=args.batch_size)
    train = keras.utils.image_dataset_from_directory(
        train_dir, seed=SEED, **dataset_options
    )
    class_names = train.class_names
    if len(class_names) < 2:
        parser.error("Se necesitan al menos dos clases en data/train.")
    if not 4 <= len(class_names) <= 7:
        print("El enunciado recomienda entre 4 y 7 clases.")
    check_image_counts(train, train_dir, class_names, 20, parser)

    validation = keras.utils.image_dataset_from_directory(
        validation_dir, class_names=class_names, shuffle=False, **dataset_options
    )
    check_image_counts(validation, validation_dir, class_names, 5, parser)
    validation = validation.prefetch(tf.data.AUTOTUNE)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_augmentation_examples(train, class_names, args.output_dir / "augmentation.png")

    results = []
    best_accuracy = -1.0
    best_name = None
    for name, learning_rate, dropout, augment in experiments:
        run_dir = args.output_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Configuración {name}: tasa={learning_rate}, dropout={dropout}")
        keras.utils.set_random_seed(SEED)
        train_run = keras.utils.image_dataset_from_directory(
            train_dir, class_names=class_names, seed=SEED, **dataset_options
        ).prefetch(tf.data.AUTOTUNE)
        model = build_model(len(class_names), dropout, augment)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        history = model.fit(
            train_run, epochs=args.epochs, validation_data=validation, shuffle=False,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_accuracy", mode="max", patience=PATIENCE,
                    restore_best_weights=True,
                ),
                keras.callbacks.CSVLogger(run_dir / "history.csv"),
            ],
        ).history
        save_accuracy_plot(history, run_dir / "accuracy.svg")
        best_epoch = max(range(len(history["val_accuracy"])),
                         key=history["val_accuracy"].__getitem__)
        accuracy = float(history["val_accuracy"][best_epoch])
        results.append({
            "name": name,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "augmentation": augment,
            "best_epoch": best_epoch + 1,
            "validation_accuracy": accuracy,
        })
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = name
            model.save(args.output_dir / "model.keras")

    (args.output_dir / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "experiments.json").write_text(
        json.dumps({
            "seed": SEED,
            "epoch_limit": args.epochs,
            "batch_size": args.batch_size,
            "patience": PATIENCE,
            "selected": best_name,
            "runs": results,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Modelo seleccionado: {best_name} ({best_accuracy:.2%} en validación).")


if __name__ == "__main__":
    main()
