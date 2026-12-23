"""Comparaciones emparejadas desde los CSV versionados, sin imágenes ni pesos."""
import csv
from pathlib import Path

import numpy as np


def resultados(modelo):
    serie = "ronda3" if modelo in ("t6", "t7") else "ronda2"
    for semilla in (1337, 1338, 1339):
        ruta = Path("informe") / serie / f"{modelo}_s{semilla}" / "evaluacion_val"
        with (ruta / "predicciones.csv").open(encoding="utf-8-sig") as f:
            filas = list(csv.DictReader(f))
        valores = {(r["file"], r["actual"]): int(r["actual"] == r["predicted"]) for r in filas}
        if len(valores) != 365 or len(filas) != len(valores):
            raise ValueError(f"Validación incompleta o repetida en {ruta}")
        yield valores


def comparar():
    datos = {m: list(resultados(m)) for m in ("t5", "t6", "t3b", "t4", "t7")}
    claves = sorted(datos["t5"][0])
    if any(sorted(d) != claves for serie in datos.values() for d in serie):
        raise ValueError("Las imágenes o sus etiquetas no coinciden")
    matrices = {m: np.array([[d[k] for k in claves] for d in serie]) for m, serie in datos.items()}
    indices = np.random.default_rng(1337).integers(0, len(claves), (10000, len(claves)), dtype=np.int32)
    t5 = matrices.pop("t5")
    for modelo, matriz in matrices.items():
        delta = (t5 - matriz).mean(axis=0) * 100
        bajo, alto = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        print(f"T5 frente a {modelo.upper()}  {delta.mean():+.2f} pp  [{bajo:+.2f}, {alto:+.2f}]"
              f"  corregidos {int((t5 > matriz).sum())}  perdidos {int((t5 < matriz).sum())}")


if __name__ == "__main__":
    comparar()
