"""Paso 2: mejora de la CNN propia, un factor cada vez (búsqueda voraz por validación)."""
import argparse
import csv
import json
from pathlib import Path
from time import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report
from torchvision import datasets

from exp_comun import cargador, entrenar, exigir_cuda
from modelo import crear_modelo_v2, device, train_transform, validation_transform
from transfer import guardar_matriz, predecir

ROOT = Path(__file__).resolve().parent
SEED = 1337
INICIAL = dict(dropout=0.40, bn=False, filtros=(32, 64, 128), lr=1e-3, aumento=False)
CAMPOS = ["prueba", "cambio", "dropout", "bn", "filtros", "lr", "aumento", "epocas_ejecutadas",
          "mejor_epoca", "train_accuracy", "val_accuracy", "val_loss", "tiempo_segundos",
          "parametros_entrenables", "dispositivo", "comparada_con", "val_mejor_previa", "conclusion"]


def pruebas(mejor):
    """Pruebas en orden; cada una cambia un solo factor respecto a la mejor vigente."""
    return [
        ("E_bn", "BatchNorm tras cada convolución", lambda c: {**c, "bn": True}),
        ("E_f", "el doble de filtros",
         lambda c: {**c, "filtros": tuple(2 * f for f in c["filtros"])}),
        ("E_b4", "un cuarto bloque (256 filtros)", lambda c: {**c, "filtros": c["filtros"] + (256,)}),
        ("E_lr3e-3", "lr 3e-3", lambda c: {**c, "lr": 3e-3}),
        ("E_lr3e-4", "lr 3e-4", lambda c: {**c, "lr": 3e-4}),
        ("E_do02", "dropout 0,2", lambda c: {**c, "dropout": 0.2}),
        ("E_do05", "dropout 0,5", lambda c: {**c, "dropout": 0.5}),
        ("E_aug", "aumento de datos (invertido)", lambda c: {**c, "aumento": not c["aumento"]}),
    ]


def guardar_resumen(filas, destino):
    with open(destino / "resumen.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    figura, eje = plt.subplots(figsize=(8, 0.5 * len(filas) + 1.5))
    eje.barh([f["prueba"] for f in filas][::-1], [f["val_accuracy"] for f in filas][::-1],
             color=["tab:green" if f["conclusion"].startswith(("ADOPTADA", "PUNTO")) else "tab:gray"
                    for f in filas][::-1])
    eje.set_xlim(0.5, 1.0)
    eje.set_xlabel("Accuracy de validación (verde: se queda; gris: se descarta)")
    figura.tight_layout()
    figura.savefig(destino / "comparacion_validacion.png", dpi=120)
    plt.close(figura)


def main():
    parser = argparse.ArgumentParser(description="Paso 2: mejorar la CNN propia.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "informe" / "cnn_mejoras")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "cnn_mejoras")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    exigir_cuda("cnn_mejoras")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    d, b, w = args.data_dir, args.batch_size, args.workers
    plain = datasets.ImageFolder(d / "train", transform=validation_transform)
    augmented = datasets.ImageFolder(d / "train", transform=train_transform)
    val = datasets.ImageFolder(d / "val", transform=validation_transform)
    test = datasets.ImageFolder(d / "test", transform=validation_transform)
    clases = plain.classes
    t_total = time()

    def ejecutar(nombre, cfg):
        print(f"== {nombre}: {cfg}", flush=True)
        torch.manual_seed(SEED)
        model = crear_modelo_v2(len(clases), cfg["dropout"], cfg["bn"], cfg["filtros"]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        m = entrenar(model, opt,
                     cargador(augmented if cfg["aumento"] else plain, b, w, True, SEED),
                     cargador(val, b, w), None, 100, args.report_dir / nombre, f"CNN {nombre}",
                     {"prueba": nombre, **{k: str(v) if k == "filtros" else v
                                           for k, v in cfg.items()}})
        torch.save(model.state_dict(), args.output_dir / f"{nombre}.pth")
        return m

    filas = []
    mejor_cfg, mejor_nombre = dict(INICIAL), "referencia"
    m = ejecutar("referencia", mejor_cfg)
    m.update(cambio="referencia: dropout 0,40, sin BN, 32/64/128, lr 1e-3, sin aumento",
             comparada_con="", val_mejor_previa="", conclusion="PUNTO DE PARTIDA")
    filas.append(m)
    mejor_val = m["val_accuracy"]
    guardar_resumen(filas, args.report_dir)

    for nombre, cambio, aplicar in pruebas(mejor_cfg):
        cfg = aplicar(mejor_cfg)
        m = ejecutar(nombre, cfg)
        v = m["val_accuracy"]
        m.update(cambio=cambio, comparada_con=mejor_nombre, val_mejor_previa=mejor_val)
        if v > mejor_val:
            m["conclusion"] = f"ADOPTADA: val {mejor_val:.4f} -> {v:.4f}"
            mejor_cfg, mejor_nombre, mejor_val = cfg, nombre, v
        else:
            m["conclusion"] = f"DESCARTADA: val {v:.4f} no supera {mejor_val:.4f}"
        filas.append(m)
        guardar_resumen(filas, args.report_dir)
        print(f"   -> {m['conclusion']}", flush=True)

    # Evaluación única de la mejor final en test.
    print(f"\nMejor CNN propia: {mejor_nombre} {mejor_cfg} (val {mejor_val:.4f})", flush=True)
    model = crear_modelo_v2(len(clases), mejor_cfg["dropout"], mejor_cfg["bn"],
                            mejor_cfg["filtros"]).to(device)
    model.load_state_dict(torch.load(args.output_dir / f"{mejor_nombre}.pth", map_location=device))
    y, p = predecir(model, cargador(test, b, w))
    acc = float((y == p).mean())
    guardar_matriz(y, p, clases, f"Matriz de confusión (test): CNN {mejor_nombre}",
                   args.report_dir / "mejor_test_matriz.png")
    (args.report_dir / "mejor_test_report.txt").write_text(
        classification_report(y, p, target_names=clases, digits=4), encoding="utf-8")
    (args.report_dir / "mejor_test.json").write_text(json.dumps(
        {"prueba": mejor_nombre, "config": {**mejor_cfg, "filtros": list(mejor_cfg["filtros"])},
         "val_accuracy": mejor_val, "test_accuracy": acc, "imagenes_test": len(y),
         "dispositivo": str(device)}, indent=2) + "\n", encoding="utf-8")
    print(f"Acierto en test ({mejor_nombre}): {acc:.4f}")
    print(f"Tiempo total del paso 2: {time() - t_total:.0f} s", flush=True)


if __name__ == "__main__":
    main()
