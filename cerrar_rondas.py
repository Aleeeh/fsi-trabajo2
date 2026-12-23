"""Fija la selección de validación por ronda y registra el ganador global."""
import json
import shutil
from comparar_rondas import BASE, RONDAS, SEMILLAS, comparar
from select_model import select
from exp_comun import check_open, selected


def cerrar():
    check_open(BASE / "outputs/datos-v2")
    ranking = comparar(pesos=True)
    destinos = BASE / "informe/cierre"
    decisiones = {}
    for serie, _, modelos in RONDAS:
        carpeta = BASE / "outputs" / serie
        decision = select(carpeta, modelos.split(), SEMILLAS)
        selected(carpeta)
        decisiones[serie] = decision
        destino = destinos / serie
        destino.mkdir(exist_ok=True, parents=True)
        for fichero in ("selection.json", "resumen.csv", "por_semilla.csv"):
            shutil.copyfile(carpeta / fichero, destino / fichero)
    ganador = ranking[0]
    serie = ganador["serie"]
    elegida = decisiones[serie]
    if elegida["winner"]["model"] != ganador["modelo"]:
        raise ValueError("La selección de la serie difiere del máximo global")
    cierre = dict(serie=serie, modelo=ganador["modelo"], semilla=SEMILLAS[0],
                  configuraciones=len(ranking), validacion=ganador,
                  checkpoint=elegida["checkpoint"], sha256=elegida["sha256"],
                  manifest=elegida["protocol"]["manifest"])
    path = destinos / "seleccion_global.json"
    if path.exists() and json.loads(path.read_text()) != cierre:
        raise ValueError("Ya existe otra selección global")
    path.write_text(json.dumps(cierre, indent=2) + "\n", encoding="utf-8")
    print(cierre)


if __name__ == "__main__":
    cerrar()
