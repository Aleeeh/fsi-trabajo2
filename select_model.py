"""Fija la decisión antes de evaluar. Solo lee las métricas de validación."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from prepare_data import sha256, write_csv
from exp_comun import SERIES


def select(root, models, seeds):
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Se necesitan al menos dos semillas distintas sin repetición")
    rows, summary, common = [], [], None
    for name in models:
        runs = []
        for seed in seeds:
            folder = root / f"{name}_s{seed}"
            data = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            meta, best = data["meta"], data["best"]
            if meta["smoke"] or meta["model"] != name or meta["seed"] != seed:
                raise ValueError(f"Ejecución no válida para comparar: {folder}")
            if sha256(folder / "model.pth") != data["sha256"]:
                raise ValueError(f"Pesos distintos de los registrados: {folder}")
            protocol = {k: meta[k] for k in ("manifest", "classes", "monitor", "batch_size",
                                             "patience", "workers", "torch", "torchvision", "device",
                                             "recipe", "python", "cuda")}
            if common is not None and protocol != common:
                raise ValueError("Se mezclan protocolos o repartos")
            common = protocol
            if runs and (meta["config"], meta["limit"]) != config:
                raise ValueError("Configuraciones diferentes para el mismo modelo")
            config = meta["config"], meta["limit"]
            runs.append(dict(model=name, seed=seed, **best,
                             total_seconds=sum(x["seconds"] for x in data["phases"].values())))
        rows.extend(runs)
        acc = [r["val_accuracy"] for r in runs]
        summary.append(dict(model=name, n=len(acc), val_mean=mean(acc), val_sd=stdev(acc),
                            loss_mean=mean(r["val_loss"] for r in runs),
                            seconds_mean=mean(r["total_seconds"] for r in runs)))
    # Regla prefijada: mayor media, menor dispersión, nombre. La semilla se
    # fija por adelantado para evitar elegir la mejor de las tres ejecuciones.
    winner = min(summary, key=lambda r: (-r["val_mean"], r["val_sd"], r["model"]))
    checkpoint = root / f"{winner['model']}_s{seeds[0]}" / "model.pth"
    decision = dict(protocol=common, candidates=models, seeds=seeds, winner=winner,
                    checkpoint=checkpoint.relative_to(root).as_posix(), sha256=sha256(checkpoint))
    target = root / "selection.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != decision:
        raise ValueError("Ya hay otra selección cerrada en esta serie")
    # Las variantes con planificador también registran lr_layer4 y lr_fc.
    campos = dict.fromkeys(k for row in rows for k in row)
    write_csv(root / "por_semilla.csv", [{**campos, **row} for row in rows])
    write_csv(root / "resumen.csv", summary)
    target.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(winner, checkpoint)
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=SERIES)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    args = p.parse_args()
    select(args.root, args.models, args.seeds)
