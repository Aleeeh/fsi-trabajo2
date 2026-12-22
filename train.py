import argparse
from collections import Counter
import copy
import csv
import json
from pathlib import Path
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from modelo import crear_modelo, device, train_transform, validation_transform

ROOT = Path(__file__).resolve().parent
SEED = 1337
PATIENCE = 10  # Épocas sin mejorar que esperamos antes de parar
EXPERIMENTS = (
    # nombre, tasa de aprendizaje, dropout, data augmentation
    ("referencia", 0.001, 0.25, False),
    ("aumento", 0.001, 0.25, True),
    # v3: ajustes sobre la mejor versión anterior (la referencia, sin aumento)
    ("adam_0003", 0.0003, 0.25, False),
    ("dropout_04", 0.001, 0.40, False),
)


def check_image_counts(dataset, directory, minimum, parser):
    counts = Counter(dataset.targets)
    print(f"{directory.name}: " + ", ".join(
        f"{name}={counts[i]}" for i, name in enumerate(dataset.classes)
    ))
    insufficient = [name for i, name in enumerate(dataset.classes) if counts[i] < minimum]
    if insufficient:
        parser.error(
            f"{directory} requiere al menos {minimum} imágenes por clase. "
            f"Faltan imágenes en: {', '.join(insufficient)}."
        )


def save_augmentation_examples(train_dir, destination):
    # Misma carpeta sin transformaciones: devuelve las fotos originales (PIL).
    originals = datasets.ImageFolder(train_dir)
    generator = torch.Generator().manual_seed(SEED)
    picks = torch.randperm(len(originals), generator=generator)[:3].tolist()
    figure, axes = plt.subplots(3, 5, figsize=(12, 7.5))
    for row, index in enumerate(picks):
        image, label = originals[index]
        for column in range(5):
            shown = validation_transform(image) if column == 0 else train_transform(image)
            axes[row, column].imshow(shown.permute(1, 2, 0))  # (alto, ancho, canales)
            axes[row, column].axis("off")
        axes[row, 0].set_title(f"Original ({originals.classes[label]})")
    figure.suptitle("Data augmentation: la foto original y cuatro variantes aleatorias")
    figure.tight_layout()
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def save_history_plot(history, title, destination):
    figure = plt.figure()
    plt.plot(history["accuracy"], label="training")
    plt.plot(history["val_accuracy"], label="validation")
    plt.plot(history["loss"], label="loss")
    plt.title(title)
    plt.ylabel("accuracy")
    plt.xlabel("epoch")
    plt.legend(loc="upper right")
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def run_epoch(model, loader, loss_fn, optimizer=None):
    # Entrena una época si se le pasa un optimizador; si no, solo evalúa.
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(x)
            correct += (pred.argmax(dim=1) == y).sum().item()
            n += len(x)
    return total_loss / n, correct / n


def fit(model, train_loader, validation_loader, optimizer, epochs, patience):
    loss_fn = nn.CrossEntropyLoss()
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_acc, best_weights, waiting = -1.0, None, 0
    for epoch in range(epochs):
        t0 = time()
        loss, acc = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, validation_loader, loss_fn)
        for key, value in zip(history, (loss, acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"Época {epoch + 1:3d} - {time() - t0:.0f}s - loss: {loss:.4f} - accuracy: {acc:.4f}"
              f" - val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}", flush=True)

        # Early stopping: guardamos los mejores pesos y paramos si no mejora.
        if val_acc > best_acc:
            best_acc, best_weights, waiting = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            waiting += 1
            if waiting >= patience:
                print(f"Early stopping: {patience} épocas sin mejorar. "
                      f"Mejor val_accuracy: {best_acc:.4f}")
                break
    model.load_state_dict(best_weights)  # Recuperamos los mejores pesos
    return history


def main():
    parser = argparse.ArgumentParser(description="Compara configuraciones de CNN.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4,
                        help="Procesos que cargan las imágenes en paralelo.")
    parser.add_argument("--seed", type=int, default=SEED, help="Semilla de entrenamiento.")
    parser.add_argument(
        "--experiments", nargs="+", choices=[e[0] for e in EXPERIMENTS],
        help="Configuraciones que se entrenan (por defecto, todas).",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs y --batch-size deben ser positivos.")
    experiments = [e for e in EXPERIMENTS
                   if args.experiments is None or e[0] in args.experiments]
    print("Usando:", device)

    # DATA SOURCE --------------------------------------------------
    # Entrenamiento y validación están en carpetas distintas. El data
    # augmentation solo se aplica al conjunto de entrenamiento.
    train_dir = args.data_dir / "train"
    validation_dir = args.data_dir / "val"
    plain_train = datasets.ImageFolder(train_dir, transform=validation_transform)
    augmented_train = datasets.ImageFolder(train_dir, transform=train_transform)
    validation_set = datasets.ImageFolder(validation_dir, transform=validation_transform)
    class_names = plain_train.classes
    if len(class_names) < 2:
        parser.error("Se necesitan al menos dos clases en data/train.")
    if not 4 <= len(class_names) <= 7:
        print("El enunciado recomienda entre 4 y 7 clases.")
    if validation_set.classes != class_names:
        parser.error("data/val debe tener las mismas carpetas de clase que data/train.")
    check_image_counts(plain_train, train_dir, 20, parser)
    check_image_counts(validation_set, validation_dir, 5, parser)

    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers,
                          persistent_workers=args.workers > 0)
    validation_loader = DataLoader(validation_set, **loader_options)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_augmentation_examples(train_dir, args.output_dir / "augmentation.png")

    results = []
    best_accuracy = -1.0
    best_name = None
    for name, learning_rate, dropout, augment in experiments:
        run_dir = args.output_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Configuración {name}: tasa={learning_rate}, dropout={dropout}, "
              f"aumento={'sí' if augment else 'no'}")
        torch.manual_seed(args.seed)
        train_loader = DataLoader(
            augmented_train if augment else plain_train, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), **loader_options,
        )

        # MODEL --------------------------------------------------
        model = crear_modelo(len(class_names), dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        # TRAINING --------------------------------------------------
        history = fit(model, train_loader, validation_loader, optimizer,
                      args.epochs, PATIENCE)

        with open(run_dir / "history.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["epoch", *history])
            writer.writerows([i + 1, *values] for i, values in enumerate(zip(*history.values())))
        save_history_plot(history, f"Entrenamiento: {name}", run_dir / "accuracy.png")

        best_epoch = max(range(len(history["val_accuracy"])),
                         key=history["val_accuracy"].__getitem__)
        accuracy = history["val_accuracy"][best_epoch]
        results.append({
            "name": name,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "augmentation": augment,
            "epochs_run": len(history["val_accuracy"]),
            "best_epoch": best_epoch + 1,
            "train_accuracy": history["accuracy"][best_epoch],
            "validation_accuracy": accuracy,
        })

        # SAVING --------------------------------------------------
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_name = name
            torch.save(model.state_dict(), args.output_dir / "model.pth")

    (args.output_dir / "class_names.json").write_text(
        json.dumps(class_names, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "experiments.json").write_text(
        json.dumps({
            "seed": args.seed,
            "epoch_limit": args.epochs,
            "batch_size": args.batch_size,
            "patience": PATIENCE,
            "device": str(device),
            "selected": best_name,
            "runs": results,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Modelo seleccionado: {best_name} ({best_accuracy:.2%} en validación).")


if __name__ == "__main__":
    main()
