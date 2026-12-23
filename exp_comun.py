"""Integridad de los artefactos que comparten entrenamiento, selección e inferencia."""
import json
from pathlib import Path

from prepare_data import sha256

SERIES = Path("outputs/entrenamiento-v2")
ROOT = Path(__file__).resolve().parent


def global_checkpoint(root=ROOT):
    """Usa exclusivamente el cierre global, incluso sin selecciones locales."""
    decision = json.loads((root / "informe/cierre/seleccion_global.json").read_text(encoding="utf-8"))
    path = root / "outputs" / decision["serie"] / decision["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Faltan los pesos seleccionados. Consulta DEMO.md. Ruta esperada: {path}")
    if sha256(path) != decision["sha256"]:
        raise ValueError("Los pesos no corresponden al cierre de la práctica.")
    return path


def selected(root):
    if root is None:
        return global_checkpoint()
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
