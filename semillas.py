"""Paso 1: CNN base y ResNet18 (T2, T3b) con tres semillas de entrenamiento; media y desviación."""
import argparse
import copy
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
from modelo import (crear_modelo, crear_resnet18, device, eval_tf_resnet, train_tf_resnet,
                    validation_transform)
from transfer import Resnet, configurar

ROOT = Path(__file__).resolve().parent
SEMILLAS = (1337, 1338, 1339)
MODELOS = ("CNN_base", "ResNet18_T2", "ResNet18_T3b")


def escribir_resumen(filas, destino):
    por_semilla = destino / "por_semilla.csv"
    with open(por_semilla, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modelo", "semilla", "mejor_epoca", "train_accuracy", "val_accuracy",
                    "val_loss", "test_accuracy", "tiempo_segundos"])
        for r in filas:
            w.writerow([r["modelo"], r["semilla"], r["mejor_epoca"], r["train_accuracy"],
                        r["val_accuracy"], r["val_loss"], r["test_accuracy"], r["tiempo_segundos"]])
    resumen = []
    for modelo in MODELOS:
        rs = [r for r in filas if r["modelo"] == modelo]
        if not rs:
            continue
        val = np.array([r["val_accuracy"] for r in rs])
        test = np.array([r["test_accuracy"] for r in rs])
        sd = (lambda a: float(a.std(ddof=1)) if len(a) > 1 else float("nan"))
        resumen.append({"modelo": modelo, "n_semillas": len(rs),
                        "val_media": val.mean(), "val_std": sd(val),
                        "test_media": test.mean(), "test_std": sd(test),
                        "tiempo_medio_s": float(np.mean([r["tiempo_segundos"] for r in rs]))})
    with open(destino / "resumen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    figura, eje = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(resumen))
    for k, (clave, etiqueta) in enumerate((("val", "Validación"), ("test", "Prueba (test)"))):
        eje.bar(x + (k - 0.5) * 0.35, [r[f"{clave}_media"] for r in resumen], 0.35,
                yerr=[0 if np.isnan(r[f"{clave}_std"]) else r[f"{clave}_std"] for r in resumen],
                capsize=4, label=etiqueta)
    eje.set_xticks(x, [r["modelo"] for r in resumen])
    eje.set_ylim(0.6, 1.0)
    eje.set_ylabel("Accuracy (media ± desviación típica)")
    eje.set_title("Tres semillas por modelo")
    eje.legend()
    eje.grid(axis="y", alpha=0.3)
    figura.tight_layout()
    figura.savefig(destino / "barras_semillas.png", dpi=120)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description="Paso 1: tres semillas.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "informe" / "gpu_semillas")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    exigir_cuda("semillas")
    torch.set_num_threads(4)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    d = args.data_dir

    cnn_train = datasets.ImageFolder(d / "train", transform=validation_transform)
    cnn_val = datasets.ImageFolder(d / "val", transform=validation_transform)
    cnn_test = datasets.ImageFolder(d / "test", transform=validation_transform)
    rn_plain = datasets.ImageFolder(d / "train", transform=eval_tf_resnet)
    rn_aug = datasets.ImageFolder(d / "train", transform=train_tf_resnet)
    rn_val = datasets.ImageFolder(d / "val", transform=eval_tf_resnet)
    rn_test = datasets.ImageFolder(d / "test", transform=eval_tf_resnet)
    n = len(cnn_train.classes)
    b, w = args.batch_size, args.workers
    filas = []
    t_total = time()

    def registrar(m):
        filas.append(m)
        escribir_resumen(filas, args.report_dir)

    for semilla in SEMILLAS:
        print(f"\n######## Semilla {semilla} ########", flush=True)
        # (a) CNN base: dropout 0,40, lr 1e-3, sin aumento, hasta 100 épocas.
        print(f"== CNN_base semilla {semilla}", flush=True)
        torch.manual_seed(semilla)
        model = crear_modelo(n, 0.4).to(device)
        m = entrenar(model, torch.optim.Adam(model.parameters(), lr=1e-3),
                     cargador(cnn_train, b, w, True, semilla), cargador(cnn_val, b, w),
                     cargador(cnn_test, b, w), 100,
                     args.report_dir / f"CNN_base_s{semilla}", f"CNN base (semilla {semilla})",
                     {"modelo": "CNN_base", "semilla": semilla})
        registrar(m)

        # (b) T2 y (c) T3b: extractor y después fine-tuning de layer4+fc.
        for modelo, aumento in (("ResNet18_T2", False), ("ResNet18_T3b", True)):
            pesos = None
            for fase in ("extractor", "parcial"):
                print(f"== {modelo} semilla {semilla}: fase {fase}", flush=True)
                torch.manual_seed(semilla)
                red = Resnet(crear_resnet18(n), fase == "extractor").to(device)
                if pesos is not None:
                    red.load_state_dict(pesos)
                opt = configurar(red, fase)
                nombre = f"{modelo}_{'fase1_extractor' if fase == 'extractor' else 'final'}_s{semilla}"
                es_final = fase == "parcial"
                m = entrenar(red, opt,
                             cargador(rn_aug if aumento else rn_plain, b, w, True, semilla),
                             cargador(rn_val, b, w), cargador(rn_test, b, w), 30,
                             args.report_dir / nombre,
                             f"{modelo} {fase} (semilla {semilla})",
                             {"modelo": modelo if es_final else f"{modelo}_extractor",
                              "semilla": semilla, "aumento": aumento, "fase": fase})
                pesos = copy.deepcopy(red.state_dict())
                if es_final:
                    registrar(m)
    print(f"\nTiempo total del paso 1: {time() - t_total:.0f} s", flush=True)


if __name__ == "__main__":
    main()
