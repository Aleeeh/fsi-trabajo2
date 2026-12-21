"""Integridad de los artefactos que comparten entrenamiento, selección e inferencia."""
import json
from pathlib import Path

from prepare_data import sha256

SERIES = Path("outputs/entrenamiento-v2")


def selected(root):
    decision = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    path = root / decision["checkpoint"]
    if sha256(path) != decision["sha256"]:
        raise ValueError("Los pesos han cambiado desde la selección")
    return path


def code_version():
    """Detecta cambios de la receta aunque el directorio de trabajo tenga modificaciones."""
    root = Path(__file__).parent
    return {f: sha256(root / f) for f in ("train.py", "modelo.py", "transfer.py")}


def check_open(data):
    if (data / "test_usado.json").exists():
        raise ValueError("El reparto ya se evaluó en prueba. Consulta el informe guardado.")
