"""Ensayo del cierre y medición opcional. Solo procesa validación."""
import argparse
import csv
import json
import platform
from pathlib import Path
import shutil
import statistics
import tempfile
import time

import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from evaluate import evaluate
from exp_comun import global_checkpoint, check_open
from modelo import restore
from prepare_data import DEFAULT, sha256


@torch.inference_mode()
def medir(path):
    net, tf, _ = restore(path)
    net.eval()
    ds = ImageFolder(DEFAULT / "val", transform=tf)
    lotes = list(DataLoader(ds, batch_size=32))
    resultado = dict(torch=str(torch.__version__), hilos=torch.get_num_threads(),
                     cpu=platform.processor(), sha256=sha256(path), imagenes=len(ds), lote=32)
    etiquetas = torch.cat([y for _, y in lotes])
    referencia = None
    for equipo in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        net.to(equipo)
        entradas = [x.to(equipo) for x, _ in lotes]

        def pasada():
            pred = torch.cat([net(x).argmax(1) for x in entradas])
            if equipo == "cuda":
                torch.cuda.synchronize()
            return pred

        pasada()
        tiempos = []
        for _ in range(5):
            inicio = time.perf_counter()
            pred = pasada()
            tiempos.append(time.perf_counter() - inicio)
        pred = pred.cpu()
        if referencia is None:
            referencia = pred
        resultado[equipo + "_inferencia"] = dict(
            segundos=tiempos, mediana=statistics.median(tiempos),
            aciertos=int((pred == etiquetas).sum()), diferencias_cpu=int((pred != referencia).sum()))
    if torch.cuda.is_available():
        resultado["gpu"] = torch.cuda.get_device_name()
    return resultado


def ensayar(medir_tiempos=False):
    check_open(DEFAULT)
    path = global_checkpoint()
    for carpeta in (DEFAULT, path.parent):
        with tempfile.TemporaryFile(dir=carpeta) as archivo:
            archivo.write(b"ok")
        print(carpeta, shutil.disk_usage(carpeta).free // 2**20, "MiB libres")
    if (path.parent / "evaluacion_test").exists():
        raise FileExistsError("Ya existe un directorio de evaluación final. Revisar el historial.")
    dest = Path("outputs/ensayo-validacion")
    metrics = evaluate(None, DEFAULT, validation_dir=dest)
    ref = Path("informe") / path.parent.relative_to(Path(__file__).resolve().parent / "outputs")
    def leer(folder):
        with (folder / "predicciones.csv").open(encoding="utf-8-sig") as f:
            return [(r["file"], r["actual"], r["predicted"]) for r in csv.DictReader(f)]
    if leer(dest) != leer(ref / "evaluacion_val"):
        raise ValueError("Las predicciones difieren del cierre. Revisar dispositivo y entorno.")
    print("Predicciones reproducidas", metrics["checkpoint_sha256"])
    if medir_tiempos:
        datos = json.dumps(medir(path), indent=2)
        (dest / "tiempos.json").write_text(datos, encoding="utf-8")
        print(datos)
    check_open(DEFAULT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medir", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ensayar(args.medir)
