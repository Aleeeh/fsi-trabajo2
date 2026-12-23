"""Diagnóstico en validación por defecto. Test explícito tras cerrar la selección."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report

from modelo import device, restore
from exp_comun import selected, check_open
from prepare_data import DEFAULT, sha256, verify, write_csv
from transfer import guardar_matriz
import matplotlib.pyplot as plt


def examples(rows, folder, dest):
    """Errores más seguros y aciertos menos seguros para inspección."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for correct, line in zip((False, True), axes):
        subset = sorted((r for r in rows if r["correct"] == correct),
                        key=lambda r: r["confidence"], reverse=not correct)
        for ax in line:
            ax.axis("off")
        for ax, row in zip(line, subset):
            ax.imshow(plt.imread(folder / row["file"]))
            ax.set_title(f"{row['actual']} → {row['predicted']} ({row['confidence']:.1%})")
    fig.tight_layout()
    fig.savefig(dest / "ejemplos.png")
    plt.close(fig)


@torch.inference_mode()
def evaluate(root, data, final=False, checkpoint=None, *, validation_dir=None):
    if final and validation_dir is not None:
        raise ValueError("El destino alternativo solo sirve para validación")
    if final and checkpoint is not None:
        raise ValueError("El test requiere la selección cerrada")
    if final:
        check_open(data)
    path = checkpoint or selected(root)
    if final:
        registro = Path(__file__).resolve().parent / "informe/cierre/seleccion_global.json"
        if registro.exists():
            cierre = json.loads(registro.read_text(encoding="utf-8"))
            reparto = json.loads((data / "dataset.json").read_text(encoding="utf-8"))
            if reparto["manifest"] == cierre["manifest"] and sha256(path) != cierre["sha256"]:
                raise ValueError("Este reparto tiene otra selección global. Consulta informe/cierre.")
    net, tf, meta = restore(path)
    if final and meta["smoke"]:
        raise ValueError("La prueba rápida no sirve como modelo final")
    split = "test" if final else "val"
    info = verify(data, (split,))
    if info["manifest"] != meta["manifest"]:
        raise ValueError("El checkpoint corresponde a otro reparto")
    folder = data / split
    dataset = ImageFolder(folder, transform=tf)
    classes = dataset.classes
    if classes != meta["classes"]:
        raise ValueError("Las clases o su orden han cambiado")
    dest = validation_dir or path.parent / f"evaluacion_{split}"
    # Una sola reserva por reparto incluso si se cambia la carpeta de resultados.
    lock = data / "test_usado.json"
    if final:
        with lock.open("x", encoding="utf-8") as file:
            json.dump(dict(checkpoint=str(path.resolve()), sha256=sha256(path)), file)
    dest.mkdir(parents=True, exist_ok=True)
    predicted, confidence = [], []
    for images, _ in DataLoader(dataset, batch_size=32):
        probs, labels = net(images.to(device)).softmax(dim=1).max(dim=1)
        predicted.extend(labels.tolist())
        confidence.extend(probs.tolist())
    rows = [dict(file=Path(file).relative_to(folder).as_posix(), actual=classes[y],
                 predicted=classes[p], confidence=c, correct=y == p)
            for (file, y), p, c in zip(dataset.samples, predicted, confidence)]
    write_csv(dest / "predicciones.csv", rows)
    metrics = classification_report(dataset.targets, predicted, labels=range(len(classes)),
                                    target_names=classes, output_dict=True, zero_division=0)
    metrics.update(split=split, manifest=info["manifest"], external_test=info["external"],
                   model=meta["model"], seed=meta["seed"], checkpoint_sha256=sha256(path))
    (dest / "report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    guardar_matriz(dataset.targets, predicted, classes, f"{meta['model']} · {split}",
                   dest / "matriz.png")
    examples(rows, folder, dest)
    print(dest, "accuracy", metrics["accuracy"], "F1 macro", metrics["macro avg"]["f1-score"])
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="Selección local alternativa al cierre global")
    p.add_argument("--data-dir", type=Path, default=DEFAULT)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="Solo para validación")
    group.add_argument("--final-test", action="store_true")
    args = p.parse_args()
    evaluate(args.root, args.data_dir, args.final_test, args.checkpoint)
