"""Reconstruye el diagnóstico desde CSV. No carga redes, pesos ni fotografías."""
import csv
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "informe/final"
VAL = ROOT / "informe/ronda2/t5_s1337/evaluacion_val"


def leer(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(aciertos, n):
    z = 1.959963984540054
    p = aciertos / n
    centro = p + z*z/(2*n)
    radio = z * sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(centro + s*radio)/(1+z*z/n) for s in (-1, 1)]


def analizar(folder, split):
    cierre = json.loads((ROOT / "informe/cierre/seleccion_global.json").read_text())
    informe = json.loads((folder / "report.json").read_text())
    filas = leer(folder / "predicciones.csv")
    esperadas = {r["file"]: r["label"] for r in leer(ROOT / "auditoria/manifest.csv")
                 if r["split"] == split}
    assert len(filas) == len(esperadas) == 365
    assert {r["file"]: r["actual"] for r in filas} == esperadas
    assert informe["checkpoint_sha256"] == cierre["sha256"]
    assert informe["manifest"] == cierre["manifest"] and informe["split"] == split
    assert informe["model"] == cierre["modelo"] and informe["seed"] == cierre["semilla"]
    clases = sorted(set(esperadas.values()))
    reales = [r["actual"] for r in filas]
    pred = [r["predicted"] for r in filas]
    assert set(pred) <= set(clases)
    metricas = classification_report(reales, pred, output_dict=True)
    for k, v in metricas.items():
        assert informe[k] == v, k
    for r in filas:
        assert (r["actual"] == r["predicted"]) == (r["correct"] == "True")
        assert 0 <= float(r["confidence"]) <= 1
    errores = sorted((r for r in filas if r["actual"] != r["predicted"]),
                     key=lambda r: -float(r["confidence"]))
    n = len(filas)
    print(split, n-len(errores), wilson(n-len(errores), n), metricas["macro avg"])
    print(clases, confusion_matrix(reales, pred, labels=clases), sep="\n")
    print(Counter((r["actual"], r["predicted"]) for r in errores))
    print("Confianza media", mean(float(r["confidence"]) for r in filas))
    for umbral in (.8, .9, .95, .99):
        sub = [r for r in filas if float(r["confidence"]) >= umbral]
        print(umbral, len(sub), "fallos", sum(r["actual"] != r["predicted"] for r in sub))
    return errores, metricas


def diferencia(val, test):
    """Composición fija y bootstrap independiente de los dos aciertos binarios."""
    clases = sorted(set(val) - {"macro avg", "weighted avg", "accuracy"})
    esperados = {c: val[c]["recall"] * test[c]["support"] for c in clases}
    print("Aciertos esperados con sensibilidad de validación", esperados)
    print("Exactitud ajustada", sum(esperados.values()) / test["macro avg"]["support"])
    rng = np.random.default_rng(1337)

    def replicas(m):
        n = int(m["macro avg"]["support"])
        # Para datos 0/1, remuestrear n veces equivale a contar éxitos binomiales.
        return rng.binomial(n, m["accuracy"], 100_000) / n

    delta = replicas(test) - replicas(val)
    print("Prueba menos validación, percentiles en pp", np.percentile(100 * delta, [2.5, 97.5]))


if __name__ == "__main__":
    _, val = analizar(VAL, "val")
    errores, test = analizar(FINAL, "test")
    diferencia(val, test)
    with (FINAL / "errores.csv").open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(errores[0]))
        writer.writeheader()
        writer.writerows(errores)
