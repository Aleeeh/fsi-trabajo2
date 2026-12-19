"""Piezas comunes a semillas.py y cnn_mejoras.py (experimentos en GPU)."""
import csv
import json
from time import time

import torch
from torch.utils.data import DataLoader

from modelo import device
from train import PATIENCE, fit
from transfer import guardar_curvas, predecir


def exigir_cuda(fase):
    print(f"[{fase}] Usando: {device}", flush=True)
    if device.type != "cuda":
        raise SystemExit(f"[{fase}] CUDA no disponible: paro para no entrenar en CPU.")


def cargador(dataset, batch, workers, shuffle=False, seed=None):
    opts = dict(batch_size=batch, num_workers=workers, persistent_workers=workers > 0)
    if shuffle:
        opts.update(shuffle=True, generator=torch.Generator().manual_seed(seed))
    return DataLoader(dataset, **opts)


def entrenar(model, optimizer, train_loader, val_loader, test_loader, epochs, run_dir,
             titulo, extra):
    """Entrena con early stopping (selección por validación) y guarda history, curvas y métricas."""
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time()
    history = fit(model, train_loader, val_loader, optimizer, epochs, PATIENCE)
    segundos = time() - t0
    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", *history])
        w.writerows([i + 1, *v] for i, v in enumerate(zip(*history.values())))
    guardar_curvas(history, titulo, run_dir / "curvas.png")
    mejor = max(range(len(history["val_accuracy"])), key=history["val_accuracy"].__getitem__)
    metricas = {
        **extra,
        "dispositivo": str(device),
        "epocas_ejecutadas": len(history["loss"]),
        "mejor_epoca": mejor + 1,
        "train_accuracy": history["accuracy"][mejor],
        "val_accuracy": history["val_accuracy"][mejor],
        "val_loss": history["val_loss"][mejor],
        "tiempo_segundos": round(segundos, 1),
        "parametros_entrenables": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    if test_loader is not None:  # solo se informa; nunca se usa para elegir
        y, p = predecir(model, test_loader)
        metricas["test_accuracy"] = float((y == p).mean())
    (run_dir / "metrics.json").write_text(json.dumps(metricas, indent=2) + "\n", encoding="utf-8")
    return metricas
