"""Agrega informe/tecnicas: media ± desviación por técnica, efecto frente a la base, TTA y conjuntos.

Regla de decisión (por validación, nunca por test): una técnica «mejora» si su val media supera a
la de la base en más de la desviación de la base (y al menos 0,5 puntos), «empeora» si queda por
debajo en la misma magnitud y, en otro caso, «sin efecto claro» (diferencia dentro del ruido).
Uso: python resumen_tecnicas.py
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def sd(a):
    return float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def acc(p, y):
    return float((p.argmax(1) == y).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--informe", type=Path, default=ROOT / "informe" / "tecnicas")
    args = parser.parse_args()
    runs = {}
    for f in sorted(args.informe.glob("*/*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        m["_probs"] = np.load(f.parent / "probs.npz")
        runs.setdefault(m["nombre"], []).append(m)
    if not runs:
        raise SystemExit(f"No hay resultados en {args.informe}")
    filas = {}
    for nombre, rs in runs.items():
        val = np.array([r["val_accuracy"] for r in rs])
        test = np.array([r["test_accuracy"] for r in rs])
        vt = np.array([r["val_accuracy_tta"] for r in rs])
        tt = np.array([r["test_accuracy_tta"] for r in rs])
        pv = np.mean([r["_probs"]["val"] for r in rs], axis=0)
        pt = np.mean([r["_probs"]["test"] for r in rs], axis=0)
        filas[nombre] = dict(
            nombre=nombre, familia=rs[0]["config"]["familia"], vs=rs[0]["vs"], n=len(rs),
            val=val.mean(), val_sd=sd(val), test=test.mean(), test_sd=sd(test),
            val_tta=vt.mean(), test_tta=tt.mean(),
            train=np.mean([r["train_accuracy"] for r in rs]),
            val_conjunto=acc(pv, rs[0]["_probs"]["val_y"]), test_conjunto=acc(pt, rs[0]["_probs"]["test_y"]),
            epocas=np.mean([r["epocas_ejecutadas"] for r in rs]),
            segundos=np.mean([r["tiempo_segundos"] for r in rs]),
            params=rs[0]["parametros_entrenables"], motivo=rs[0]["motivo"])
    for f in filas.values():
        base = filas.get(f["vs"]) if f["vs"] else None
        if base is None:
            f.update(d_val=0.0, d_test=0.0, veredicto="BASE" if f["vs"] is None else "sin base")
            continue
        f["d_val"], f["d_test"] = f["val"] - base["val"], f["test"] - base["test"]
        umbral = max(base["val_sd"], 0.005)
        f["veredicto"] = ("MEJORA" if f["d_val"] > umbral else
                          "EMPEORA" if f["d_val"] < -umbral else "sin efecto claro")
    orden = sorted(filas.values(), key=lambda f: (f["familia"], -f["val"]))
    campos = ["familia", "nombre", "n", "val", "val_sd", "test", "test_sd", "train", "d_val", "d_test",
              "veredicto", "val_tta", "test_tta", "val_conjunto", "test_conjunto", "epocas",
              "segundos", "params", "vs", "motivo"]
    with open(args.informe / "resumen.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(orden)
    pc = lambda x: f"{100 * x:.2f}"
    lineas = []
    for fam, titulo in (("cnn", "CNN propia (base C0_base)"), ("resnet", "ResNet18 (base R0_base)"),
                        ("arq", "Otras arquitecturas (frente a R0_base)")):
        lineas += [f"### {titulo}", "",
                   "| Técnica | n | Val % (media ± sd) | Test % (media ± sd) | Δ val | Δ test | Veredicto | "
                   "Test TTA % | Test conjunto % |", "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
        for f in [f for f in orden if f["familia"] == fam]:
            lineas.append(f"| {f['nombre']} | {f['n']} | {pc(f['val'])} ± {pc(f['val_sd'])} | "
                          f"{pc(f['test'])} ± {pc(f['test_sd'])} | {100 * f['d_val']:+.2f} | "
                          f"{100 * f['d_test']:+.2f} | {f['veredicto']} | {pc(f['test_tta'])} | "
                          f"{pc(f['test_conjunto'])} |")
        lineas.append("")
    (args.informe / "resumen.md").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))
    for fam in ("cnn", "resnet", "arq"):
        fs = [f for f in orden if f["familia"] == fam][::-1]
        if not fs:
            continue
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(fs) + 1.5))
        col = {"MEJORA": "tab:green", "EMPEORA": "tab:red", "BASE": "tab:blue"}
        ax.barh([f["nombre"] for f in fs], [100 * f["val"] for f in fs],
                xerr=[100 * f["val_sd"] for f in fs], capsize=3,
                color=[col.get(f["veredicto"], "tab:gray") for f in fs])
        ax.set_xlim(min(100 * f["val"] for f in fs) - 5, 100)
        ax.set_xlabel("Accuracy de validación % (media ± sd; verde mejora, rojo empeora, gris sin efecto)")
        fig.tight_layout()
        fig.savefig(args.informe / f"comparacion_{fam}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main()
