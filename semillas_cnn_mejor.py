"""Repite la mejor CNN propia (E_do02) con varias semillas y da media ± desviación en val y test."""
import argparse
import csv
from pathlib import Path
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets

from exp_comun import cargador, entrenar, exigir_cuda
from modelo import crear_modelo_v2, device, validation_transform

ROOT = Path(__file__).resolve().parent
# Mejor CNN de informe/cnn_mejoras (E_do02): 4 bloques, dropout 0,2, lr 1e-3, sin aumento.
FILTROS, DROPOUT, LR = (64, 128, 256, 256), 0.2, 1e-3
MOTIVO = (
    "E_do02 fue la mejor CNN propia con la semilla 1337 (val 0,8397; test 0,8174). Como la CNN base "
    "varió ±5,5 puntos entre semillas, se repite con las semillas indicadas para saber si esa mejora "
    "es real o ruido de una sola ejecución. La selección de cada ejecución es por validación; el test "
    "solo se informa.")


def sd(a):
    return float(a.std(ddof=1)) if len(a) > 1 else float("nan")


def guardar(filas, destino):
    with open(destino / "por_semilla.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["semilla", "epocas_ejecutadas", "mejor_epoca", "train_accuracy",
                    "val_accuracy", "val_loss", "test_accuracy", "tiempo_segundos"])
        for r in filas:
            w.writerow([r["semilla"], r["epocas_ejecutadas"], r["mejor_epoca"], r["train_accuracy"],
                        r["val_accuracy"], r["val_loss"], r["test_accuracy"], r["tiempo_segundos"]])
    val = np.array([r["val_accuracy"] for r in filas])
    test = np.array([r["test_accuracy"] for r in filas])
    with open(destino / "resumen.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "n_semillas", "val_media", "val_std", "test_media", "test_std",
                    "tiempo_medio_s", "motivo"])
        w.writerow(["CNN_E_do02", len(filas), val.mean(), sd(val), test.mean(), sd(test),
                    float(np.mean([r["tiempo_segundos"] for r in filas])), MOTIVO])
    figura, eje = plt.subplots(figsize=(6, 4.5))
    for k, (datos, etiqueta) in enumerate(((val, "Validación"), (test, "Prueba (test)"))):
        eje.bar(k, datos.mean(), 0.5, yerr=0 if len(datos) < 2 else sd(datos), capsize=5,
                label=etiqueta)
        eje.scatter([k] * len(datos), datos, color="black", s=14, zorder=3)
    eje.set_xticks([0, 1], ["Validación", "Prueba (test)"])
    eje.set_ylim(0.6, 1.0)
    eje.set_ylabel("Accuracy (media ± desviación; puntos = semillas)")
    eje.set_title("CNN E_do02 con varias semillas")
    eje.grid(axis="y", alpha=0.3)
    figura.tight_layout()
    figura.savefig(destino / "barras_semillas.png", dpi=120)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description="Mejor CNN propia (E_do02) con varias semillas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "informe" / "cnn_mejor_semillas")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    parser.add_argument("--epochs", type=int, default=100, help="Máximo de épocas (paciencia 10).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    exigir_cuda("cnn_mejor_semillas")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    d, b, w = args.data_dir, args.batch_size, args.workers
    train = datasets.ImageFolder(d / "train", transform=validation_transform)
    val = datasets.ImageFolder(d / "val", transform=validation_transform)
    test = datasets.ImageFolder(d / "test", transform=validation_transform)
    n = len(train.classes)
    filas, t0 = [], time()
    for semilla in args.seeds:
        print(f"\n######## Semilla {semilla} (CNN {FILTROS}, dropout {DROPOUT}, lr {LR}) ########",
              flush=True)
        torch.manual_seed(semilla)
        model = crear_modelo_v2(n, DROPOUT, False, FILTROS).to(device)
        m = entrenar(model, torch.optim.Adam(model.parameters(), lr=LR),
                     cargador(train, b, w, True, semilla), cargador(val, b, w),
                     cargador(test, b, w), args.epochs,
                     args.report_dir / f"CNN_E_do02_s{semilla}", f"CNN E_do02 (semilla {semilla})",
                     {"modelo": "CNN_E_do02", "semilla": semilla})
        print(f"Semilla {semilla}: mejor época {m['mejor_epoca']}, val {m['val_accuracy']:.4f}, "
              f"test {m['test_accuracy']:.4f}", flush=True)
        filas.append(m)
        guardar(filas, args.report_dir)
    print(f"\nTiempo total: {time() - t0:.0f} s. Resultados en {args.report_dir}", flush=True)


if __name__ == "__main__":
    main()
