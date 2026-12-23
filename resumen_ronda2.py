"""Resume la segunda ronda. Solo accede a artefactos de entrenamiento y validación."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SERIE = ROOT / "outputs/ronda2"
DEST = ROOT / "informe/ronda2"
MODELOS = "e_aug e_aug_wd e_aug_bn e_crop e_erase t3b t4 t5 t_smooth hybrid".split()
SEMILLAS = (1337, 1338, 1339)


def leer(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def resumen():
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "auditoria/dataset.json").read_text())["manifest"]
    filas, tabla = [], []
    receta = None
    for modelo in MODELOS:
        valores = []
        celdas = []
        for seed in SEMILLAS:
            folder = SERIE / f"{modelo}_s{seed}"
            path = folder / "metrics.json"
            if not path.exists():
                celdas.append("—")
                continue
            data = json.loads(path.read_text())
            m, b = data["meta"], data["best"]
            receta = receta or m["recipe"]
            if (m["manifest"], m["seed"], m["model"], m["smoke"], m["recipe"], m["monitor"]) != (
                    manifest, seed, modelo, False, receta, "val_accuracy"):
                raise ValueError(path)
            with (folder / "model.pth").open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != data["sha256"]:
                    raise ValueError(folder)
            hist = leer(folder / "history.csv")
            if max(float(x["val_accuracy"]) for x in hist) != b["val_accuracy"]:
                raise ValueError(path)
            valores.append(100*b["val_accuracy"])
            celdas.append(f"[{valores[-1]:.2f}]({folder.name}/curvas.png)")
            fila = dict(modelo=modelo, semilla=seed, epoca=b["epoch"], epocas=b["epochs"],
                        entrenamiento=b["accuracy"], validacion=b["val_accuracy"],
                        perdida=b["val_loss"], minima=min(float(x["val_loss"]) for x in hist),
                        final=hist[-1]["val_loss"], segundos=sum(p["seconds"] for p in data["phases"].values()))
            report = folder / "evaluacion_val/report.json"
            if report.exists():
                r = json.loads(report.read_text())
                if (r["split"], r["checkpoint_sha256"], r["accuracy"]) != ("val", data["sha256"], b["val_accuracy"]):
                    raise ValueError(report)
                pred = leer(report.parent / "predicciones.csv")
                fila.update(f1_macro=r["macro avg"]["f1-score"], recall_tulips=r["tulips"]["recall"],
                            errores_90=sum(p["correct"] == "False" and float(p["confidence"]) >= .9 for p in pred))
            for file in folder.rglob("*"):
                if file.is_file() and file.suffix in {".csv", ".png", ".json"} and "evaluacion_test" not in file.parts:
                    dest = DEST / file.relative_to(SERIE)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
            filas.append(fila)
        total = f"{mean(valores):.2f} ± {stdev(valores):.2f}" if len(valores) == 3 else "—"
        tabla.append("| " + " | ".join([modelo, *celdas, total]) + " |")
    if filas:
        with (DEST / "metricas.csv").open("w", encoding="utf-8", newline="") as file:
            csv_out = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in filas for k in row)),
                                     lineterminator="\n")
            csv_out.writeheader()
            csv_out.writerows(filas)
    lineas = [f"# Segunda ronda · {len(filas)}/30 ejecuciones terminadas", "",
              "Exactitud de validación (%) en la mejor época de la última fase. Desviación muestral entre semillas. Cada cifra enlaza las curvas.",
              "", "| Modelo | 1337 | 1338 | 1339 | Media ± desv. |", "|---|---:|---:|---:|---:|", *tabla, "",
              "[Métricas por ejecución](metricas.csv) · [Diario experimental](../../DIARIO_EXPERIMENTAL.md)", ""]
    (DEST / "README.md").write_text("\n".join(lineas), encoding="utf-8")
    print(lineas[0])
    return len(filas)


if __name__ == "__main__":
    resumen()
