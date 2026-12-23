"""Audita las tres rondas por separado y compara validación sin abrir el test."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

RONDAS = [
    ("entrenamiento-v2", "v2", "base e_do02 wd4 wd3 e_aug t1 t2 t3 t3b"),
    ("ronda2", "ronda2", "e_aug e_aug_wd e_aug_bn e_crop e_erase hybrid t3b t4 t5 t_smooth"),
    ("ronda3", "ronda3", "t6 t7"),
]
SEMILLAS = [1337, 1338, 1339]
BASE = Path(__file__).resolve().parent


def leer(path):
    return json.loads(path.read_text(encoding="utf-8"))


def comparar(pesos=False):
    """Desde los informes publicados. Con pesos=True exige también copias locales íntegras."""
    manifest = leer(BASE / "auditoria/dataset.json")["manifest"]
    protocolo = None
    grupos = {}
    controles = {}
    for serie, informe, nombres in RONDAS:
        receta = None
        for nombre in nombres.split():
            valores, f1 = [], []
            config = None
            for semilla in SEMILLAS:
                carpeta = f"{nombre}_s{semilla}"
                src = BASE / "informe" / informe / carpeta
                datos = leer(src / "metrics.json")
                meta = datos["meta"]
                clave = (nombre, semilla, manifest, False, "val_accuracy")
                if tuple(meta[k] for k in ("model", "seed", "manifest", "smoke", "monitor")) != clave:
                    raise ValueError(f"Metadatos incompatibles en {src}")
                comun = {k: meta[k] for k in ("classes", "device", "batch_size", "patience",
                                              "workers", "torch", "torchvision", "python", "cuda")}
                protocolo = protocolo or comun
                receta = receta or meta["recipe"]
                config = config or (meta["config"], meta["limit"], meta["layer4_lr"])
                if (comun != protocolo or receta != meta["recipe"]
                        or config != (meta["config"], meta["limit"], meta["layer4_lr"])):
                    raise ValueError(f"Cambio de protocolo en {src}")
                if pesos:
                    local = BASE / "outputs" / serie / carpeta
                    with (local / "model.pth").open("rb") as file:
                        digest = hashlib.file_digest(file, "sha256").hexdigest()
                    if digest != datos["sha256"] or leer(local / "metrics.json") != datos:
                        raise ValueError(f"Pesos o métricas incompatibles en {local}")
                report = leer(src / "evaluacion_val/report.json")
                hist = (src / "history.csv").read_text(encoding="utf-8-sig")
                mejor = max(csv.DictReader(hist.splitlines()), key=lambda x: float(x["val_accuracy"]))
                if (report["split"] != "val" or report["checkpoint_sha256"] != datos["sha256"]
                        or float(mejor["val_accuracy"]) != report["accuracy"]
                        or int(mejor["epoch"]) != datos["best"]["epoch"]
                        or datos["best"]["val_accuracy"] != report["accuracy"]):
                    raise ValueError(f"Validación inconsistente en {src}")
                if nombre in ("e_aug", "t3b") and controles.setdefault(clave, hist) != hist:
                    raise ValueError(f"El control no se reprodujo en {src}")
                valores.append(report["accuracy"])
                f1.append(report["macro avg"]["f1-score"])
            grupos.setdefault(nombre, dict(modelo=nombre, serie=serie, s1337=valores[0],
                                           s1338=valores[1], s1339=valores[2],
                                           media=mean(valores), desviacion=stdev(valores), f1_macro=mean(f1)))
    return sorted(grupos.values(), key=lambda x: (-x["media"], x["desviacion"], x["modelo"]))


if __name__ == "__main__":
    filas = comparar(pesos=True)
    with (BASE / "informe/comparacion.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=filas[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(filas)
    print(len(filas), filas[0])
