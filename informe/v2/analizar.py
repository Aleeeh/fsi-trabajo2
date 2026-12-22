"""Genera tablas y figuras desde las copias de validación. No requiere pesos ni fotos."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = "base e_do02 wd4 wd3 e_aug t1 t2 t3 t3b".split()
SEEDS = (1337, 1338, 1339)


def read(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def save(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    stats, errors, paths = [], {}, None
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
    colors = ["#086880", "#bc4620", "#6741a4"]
    for model, ax in zip(MODELS, axes.flat):
        errors[model] = []
        for seed, color in zip(SEEDS, colors):
            folder = ROOT / f"{model}_s{seed}"
            data = json.loads((folder / "metrics.json").read_text())
            report = json.loads((folder / "evaluacion_val/report.json").read_text())
            assert report["split"] == "val" and report["checkpoint_sha256"] == data["sha256"]
            rows = read(folder / "evaluacion_val/predicciones.csv")
            current = [r["file"] for r in rows]
            if paths is None:
                paths = current
            assert paths == current and len(rows) == 365
            wrong = {r["file"]: r for r in rows if r["actual"] != r["predicted"]}
            errors[model].append(wrong)
            history = [{k: float(v) for k, v in r.items()} for r in read(folder / "history.csv")]
            best = max(history, key=lambda r: r["val_accuracy"])
            low = min(history, key=lambda r: r["val_loss"])
            assert best["val_accuracy"] == report["accuracy"] == data["best"]["val_accuracy"]
            stats.append(dict(model=model, seed=seed, epochs=len(history), best=int(best["epoch"]),
                              train=best["accuracy"], val=best["val_accuracy"], f1=report["macro avg"]["f1-score"],
                              loss=best["val_loss"], min_epoch=int(low["epoch"]), min_loss=low["val_loss"],
                              acc_min_loss=low["val_accuracy"], last_loss=history[-1]["val_loss"],
                              errors=len(wrong), over90=sum(float(r["confidence"]) >= .9 for r in wrong.values()),
                              seconds=sum(p["seconds"] for p in data["phases"].values())))
            x = range(1, len(history)+1)
            ax.plot(x, [r["val_loss"] for r in history], color=color, label=str(seed), lw=1.35)
            ax.plot(x, [r["loss"] for r in history], color=color, ls=":", lw=1, alpha=.7)
            ax.scatter(best["epoch"], best["val_loss"], color=color, s=36, zorder=5)
        ax.set_title(model, loc="left", weight="bold")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Pérdida por época · validación (continua) y entrenamiento (punteada)", weight="bold")
    fig.supxlabel("El punto marca la primera exactitud máxima de validación. T2 y T3b muestran la fase de ajuste.", fontsize=11)
    fig.savefig(ROOT / "perdidas.png", dpi=140)
    save("diagnostico.csv", stats)
    cases = []
    for path in paths:
        record = {"file": path}
        for model in MODELS:
            record[model] = sum(path in e for e in errors[model])
        cases.append(record)
    save("fallos_por_foto.csv", cases)
    # Una unidad de remuestreo por foto, con las tres semillas emparejadas.
    rng = np.random.default_rng(1337)
    idx = rng.integers(0, len(cases), (10000, len(cases)), dtype=np.int32)
    comparisons = []
    for before, after in [("base", "e_do02"), ("e_do02", "e_aug"), ("t1", "t2"),
                          ("t3", "t3b"), ("t2", "t3b"), ("t1", "t3")]:
        gain = np.array([r[before] - r[after] for r in cases]) * 100 / 3
        lo, hi = np.percentile(gain[idx].mean(axis=1), [2.5, 97.5])
        comparisons.append(dict(before=before, after=after, points=round(gain.mean(), 3),
                                p025=round(lo, 3), p975=round(hi, 3)))
    save("comparaciones.csv", comparisons)
    for model in MODELS:
        subset = [r for r in stats if r["model"] == model]
        print(model, *(round(mean(r[k] for r in subset), 4) for k in
              ("train", "val", "f1", "loss", "min_loss", "acc_min_loss", "last_loss", "over90", "seconds")),
              "sd", round(stdev(r["val"] for r in subset), 4),
              "persistent", sum(r[model] == 3 for r in cases))
        if model in ("t3b", "t2", "e_aug"):
            print(Counter((r["actual"], r["predicted"]) for e in errors[model] for r in e.values()).most_common(5))
            print([(r["best"], r["min_epoch"], r["errors"], r["over90"]) for r in subset])
    for a, b in zip(errors["t2"], errors["t3b"]):
        print("T3b corrige / introduce / comparte", len(a.keys()-b.keys()), len(b.keys()-a.keys()), len(a.keys()&b.keys()))


if __name__ == "__main__":
    main()
