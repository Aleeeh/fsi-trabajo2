"""Compara T5/6/7 sin seleccionar pesos ni acceder a imágenes de prueba."""
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

from resumen_ronda2 import ROOT, SEMILLAS, leer
from prepare_data import sha256

SERIE = ROOT / "outputs/ronda3"
DEST = ROOT / "informe/ronda3"


def resumen():
    DEST.mkdir(parents=True, exist_ok=True)
    filas, tabla = [], []
    for modelo in ("t5", "t6", "t7"):
        grupo = []
        for seed in SEMILLAS:
            folder = (ROOT / "outputs/ronda2" if modelo == "t5" else SERIE) / f"{modelo}_s{seed}"
            ref = ROOT / "outputs/ronda2" / f"t5_s{seed}"
            base = json.loads((ref / "metrics.json").read_text())["meta"]
            data = json.loads((folder / "metrics.json").read_text())
            m, b = data["meta"], data["best"]
            config = dict(base["config"], aug=modelo != "t6", smoothing=.05 if modelo == "t7" else 0)
            if (m != dict(base, model=modelo, config=config, recipe=m["recipe"])
                    or any(m["recipe"][k] != v for k, v in base["recipe"].items() if k != "modelo.py")
                    or sha256(folder / "model.pth") != data["sha256"]):
                raise ValueError(f"Protocolo o pesos incompatibles en {folder}")
            ext = ROOT / f"outputs/entrenamiento-v2/t2_s{seed}" if modelo == "t6" else ref
            if leer(folder / "extractor/history.csv") != leer(ext / "extractor/history.csv"):
                raise ValueError(f"El extractor difiere en {folder}")
            report = folder / "evaluacion_val"
            r = json.loads((report / "report.json").read_text())
            pred = leer(report / "predicciones.csv")
            hist = leer(folder / "history.csv")
            if (r["split"] != "val" or r["checkpoint_sha256"] != data["sha256"]
                    or len(pred) != 365 or r["accuracy"] != b["val_accuracy"]
                    or r["accuracy"] != max(float(x["val_accuracy"]) for x in hist)):
                raise ValueError(report)
            confident = [x for x in pred if float(x["confidence"]) >= .90]
            row = dict(modelo=modelo, semilla=seed, epoca=b["epoch"], epocas=b["epochs"],
                       aciertos=sum(x["correct"] == "True" for x in pred), val=r["accuracy"],
                       f1_macro=r["macro avg"]["f1-score"], perdida=b["val_loss"],
                       confianza90=len(confident), errores90=sum(x["correct"] == "False" for x in confident),
                       segundos=round(sum(x["seconds"] for x in data["phases"].values()), 2))
            grupo.append(row)
            if modelo != "t5":
                for src in [folder, folder / "extractor", report]:
                    for f in src.iterdir():
                        if f.suffix in {".csv", ".png", ".json"}:
                            dest = DEST / f.relative_to(SERIE)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(f, dest)
        filas.extend(grupo)
        vals = [100*x["val"] for x in grupo]
        links = [f"[{v:.2f}]({'../ronda2/' if modelo == 't5' else ''}{modelo}_s{s}/curvas.png)"
                 for v, s in zip(vals, SEMILLAS)]
        tabla.append("| " + " | ".join([modelo.upper(), *links, f"{mean(vals):.2f} ± {stdev(vals):.2f}",
                     f"{100*mean(x['f1_macro'] for x in grupo):.2f}", f"{mean(x['perdida'] for x in grupo):.3f}",
                     f"{sum(x['errores90'] for x in grupo)} / {sum(x['confianza90'] for x in grupo)}"]) + " |")
    with (DEST / "metricas.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=filas[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(filas)
    lineas = ["# Tercera ronda · Validación", "",
              "T5 se recupera de la segunda ronda. T6 quita el aumento. T7 añade suavizado a T5.",
              "Cada semilla enlaza las curvas. La última columna cuenta errores entre las predicciones con confianza ≥ 90 % sobre tres repeticiones de las mismas 365 fotos.", "",
              "| Modelo | 1337 | 1338 | 1339 | Exactitud ± desv. (%) | F1 macro (%) | Pérdida | Errores / alta confianza |",
              "|---|---:|---:|---:|---:|---:|---:|---:|", *tabla, "",
              "[Métricas](metricas.csv) · [Decisiones](../../DIARIO_EXPERIMENTAL.md) · [Créditos de las fotos](../v2/flowers_LICENSE.txt)", ""]
    (DEST / "README.md").write_text("\n".join(lineas), encoding="utf-8")
    print(*tabla, sep="\n")


if __name__ == "__main__":
    resumen()
