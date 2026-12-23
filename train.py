"""Entrenamiento y validación. La única entrada al test está en evaluate.py."""
import argparse
import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from modelo import MODELS, build, device, transform
from exp_comun import SERIES, code_version, check_open
from prepare_data import CLASSES, DEFAULT, verify, write_csv, sha256
from transfer import configurar, guardar_curvas
import matplotlib.pyplot as plt

SEEDS = (1337, 1338, 1339)
CORE = ["base", "e_do02", "t2", "t3b"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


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


def fit(model, train, val, optimizer, limit, patience, monitor, folder, *, partial_cfg=None):
    """Una fase. En empate se conserva el primer máximo (o mínimo)."""
    folder.mkdir(parents=True, exist_ok=True)
    loss_fn = nn.CrossEntropyLoss()
    train_loss = nn.CrossEntropyLoss(label_smoothing=partial_cfg.smoothing if partial_cfg else 0.0)
    scheduler = None
    if partial_cfg and partial_cfg.plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6)
    history, best, weights = [], None, None
    start = perf_counter()
    for epoch in range(1, limit + 1):
        loss, acc = run_epoch(model, train, train_loss, optimizer)
        val_loss, val_acc = run_epoch(model, val, loss_fn)
        if not np.isfinite([loss, val_loss]).all():
            raise ValueError("Pérdida no finita")
        row = dict(epoch=epoch, loss=loss, accuracy=acc, val_loss=val_loss, val_accuracy=val_acc)
        if scheduler:
            row.update(lr_layer4=optimizer.param_groups[0]["lr"], lr_fc=optimizer.param_groups[1]["lr"])
            scheduler.step(val_loss)
        history.append(row)
        print(f"{folder.name} {epoch}/{limit} train={acc:.4f} val={val_acc:.4f} "
              f"val_loss={val_loss:.4f}", flush=True)
        if best is None or (row[monitor] > best[monitor] if monitor == "val_accuracy"
                            else row[monitor] < best[monitor]):
            best = row
            weights = copy.deepcopy(model.state_dict())
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(weights)
    write_csv(folder / "history.csv", history)
    guardar_curvas({k: [r[k] for r in history] for k in best}, folder.name, folder / "curvas.png")
    return dict(**best, epochs=len(history), seconds=round(perf_counter() - start, 2),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


def loader(args, config, split, seed):
    training = split == "train"
    data = datasets.ImageFolder(args.data_dir / split, transform(config, training))
    if data.classes != CLASSES:
        raise ValueError("Orden de clases inesperado")
    if args.smoke:
        # Muestra fija de todas las clases, también al cambiar la semilla.
        targets = np.array(data.targets)
        data = Subset(data, np.concatenate([np.flatnonzero(targets == i)[:4]
                                            for i in range(len(CLASSES))]).tolist())
    return DataLoader(data, batch_size=args.batch_size, shuffle=training,
                      generator=torch.Generator().manual_seed(seed),
                      num_workers=args.workers, persistent_workers=args.workers > 0)


def augmentation_grid(data, folder, seed, config):
    """Ejemplos de entrenamiento sin alterar el estado aleatorio de los lotes."""
    from modelo import validation_transform
    train_transform = transform(config, training=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        images = datasets.ImageFolder(data / "train")
        fig, axes = plt.subplots(5, 4, figsize=(10, 12))
        for label, line in enumerate(axes):
            image, _ = images[images.targets.index(label)]
            for col, ax in enumerate(line):
                tf = train_transform if col else validation_transform
                ax.imshow(tf(image).permute(1, 2, 0))
                ax.axis("off")
            line[0].set_title(images.classes[label])
        fig.tight_layout()
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / "aumento.png")
        plt.close(fig)


def experiment(args, name, seed, info):
    cfg = MODELS[name]
    folder = args.output_dir / f"{name}_s{seed}"
    transfer = cfg.family in ("extractor", "partial")
    limit = 1 if args.smoke else args.epochs or (30 if transfer else 100)
    meta = dict(model=name, config=asdict(cfg), seed=seed, classes=CLASSES, recipe=code_version(),
                imagenet=cfg.family != "cnn", layer4_lr=cfg.layer4_lr if cfg.family == "partial" else None,
                manifest=info["manifest"], smoke=args.smoke, monitor=args.monitor,
                patience=args.patience, limit=limit, batch_size=args.batch_size,
                workers=args.workers, python=platform.python_version(), torch=str(torch.__version__),
                torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name() if device.type == "cuda" else str(device))
    result = folder / "metrics.json"
    if result.exists():
        saved = json.loads(result.read_text(encoding="utf-8"))
        if (saved["meta"] != json.loads(json.dumps(meta))
                or not (folder / "model.pth").is_file()
                or sha256(folder / "model.pth") != saved.get("sha256")):
            raise ValueError(f"{folder} incompatible. Usa otro --output-dir.")
        print("Ya completado", folder)
        return
    print(name, seed, meta["device"], flush=True)
    seed_all(seed)
    if cfg.aug and cfg.family == "cnn":
        augmentation_grid(args.data_dir, folder, seed, cfg)
    net = build(cfg, len(CLASSES), pretrained=True).to(device)
    val = loader(args, cfg, "val", seed)
    phases = ["extractor", "parcial"] if cfg.family == "partial" else [cfg.family]
    results = {}
    for phase in phases:
        # La fase parcial hereda los mejores pesos del extractor, nunca pesos de otra semilla.
        seed_all(seed)
        if transfer:
            optimizer = configurar(net, phase, cfg.layer4_lr)
        else:
            optimizer = torch.optim.Adam((p for p in net.parameters() if p.requires_grad),
                                         lr=cfg.lr, weight_decay=cfg.wd)
        path = folder if phase == phases[-1] else folder / "extractor"
        results[phase] = fit(net, loader(args, cfg, "train", seed), val, optimizer,
                             limit, args.patience, args.monitor, path,
                             partial_cfg=cfg if phase == "parcial" else None)
        torch.save(dict(**meta, phase=phase, weights=net.state_dict()), path / "model.pth")
    # metrics.json se escribe al final. Una ejecución interrumpida se repite desde su inicio.
    tmp = result.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(meta=meta, phases=results, best=results[phases[-1]],
                                   sha256=sha256(folder / "model.pth")),
                              indent=2), encoding="utf-8")
    tmp.replace(result)


def main(defaults=CORE):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT)
    p.add_argument("--output-dir", type=Path, default=SERIES)
    p.add_argument("--models", "--experiments", nargs="+", choices=list(MODELS), default=defaults)
    p.add_argument("--seeds", "--seed", nargs="+", type=int, default=SEEDS)
    p.add_argument("--monitor", choices=["val_accuracy", "val_loss"], default="val_accuracy")
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--smoke", action="store_true", help="20 fotos por partición, una época")
    args = p.parse_args()
    if min(args.batch_size, args.patience) < 1 or args.workers < 0 or (
            args.epochs is not None and args.epochs < 1):
        p.error("Comprueba lote, paciencia, trabajadores y épocas.")
    if args.smoke:
        args.output_dir /= "smoke"
    if (args.output_dir / "selection.json").exists():
        p.error("Esta serie ya tiene una selección cerrada.")
    check_open(args.data_dir)
    torch.set_num_threads(4)
    info = verify(args.data_dir, ("train", "val"))
    for seed in args.seeds:
        for name in args.models:
            experiment(args, name, seed, info)


if __name__ == "__main__":
    main()
