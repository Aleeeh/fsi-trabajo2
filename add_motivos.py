"""Añade la columna `motivo` a los resumen.csv de la GPU (por qué se probó, qué se observó, decisión)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MOTIVOS_MEJORAS = {
    "referencia": (
        "Punto de partida: la CNN de la memoria (3 bloques 32/64/128, dropout 0,40, lr 1e-3, sin aumento) "
        "repetida en la GPU con la función nueva crear_modelo_v2 para comparar todo con el mismo código. "
        "Val 0,7500 con train 0,7801: train y val casi iguales, así que el modelo se queda corto (subajuste), "
        "no sobreajusta. Por eso se prueba primero dar capacidad. Entorno: torch 2.6.0+cu124 en la RTX 4070 "
        "y reparto regenerado 2933/368/367 (sin la foto duplicada con etiquetas contradictorias)."),
    "E_bn": (
        "Hipótesis: BatchNorm tras cada convolución estabiliza y acelera el entrenamiento. Observado: val 0,7337 "
        "(-1,6 puntos) y para a las 37 épocas. No mejora y se descarta; la diferencia es de unas 6 fotos y entra "
        "en el ruido de una sola semilla (la CNN base varió ±5,5 puntos entre semillas en el paso 1)."),
    "E_f": (
        "Con train 0,78 y val 0,75 falta capacidad: se duplican los filtros (64/128/256), sin tocar nada más. "
        "Observado: val 0,7853 (+3,5 puntos) y train sube a 0,8541. Se adopta: es la primera mejora clara, "
        "con 372 mil parámetros frente a 94 mil."),
    "E_b4": (
        "Se mantiene el subajuste, así que se añade un cuarto bloque de 256 filtros (más profundidad y campo "
        "receptivo) sobre E_f. Observado: val 0,8152 (+3,0 puntos), train 0,9291. Se adopta; empieza a abrirse "
        "la distancia train-val (0,93 frente a 0,82), señal de que el siguiente factor a probar es regularizar."),
    "E_lr3e-3": (
        "Prueba por encima del óptimo para demostrar que ya no se puede ajustar más: lr 3e-3 sobre E_b4. "
        "Observado: val 0,7609 (-5,4 puntos). Se descarta (probable causa: pasos demasiado grandes con Adam, no comprobado)."),
    "E_lr3e-4": (
        "Prueba por debajo: lr 3e-4 sobre E_b4 (el lr 1e-3 de la referencia era el único valor probado hacia "
        "arriba). Observado: val 0,7908 (-2,4 puntos) y más épocas (62). Se descarta: 1e-3 queda como el "
        "mejor de los tres valores, con 3e-3 y 3e-4 a ambos lados."),
    "E_do02": (
        "Con train 0,93 y val 0,82 la red ya tiene capacidad de sobra; se prueba menos dropout (0,2) sobre "
        "E_b4 porque el dropout 0,4 pensado para el modelo pequeño ahora resta capacidad. Observado: val 0,8397 "
        "(+2,4 puntos), train 0,9690. Se adopta como mejor CNN propia."),
    "E_do05": (
        "Prueba por el otro lado del óptimo: dropout 0,5 sobre E_do02. Observado: val 0,8125 (-2,7 puntos). "
        "Se descarta: más regularización perjudica, lo que confirma que 0,2 está mejor que 0,4 y 0,5."),
    "E_aug": (
        "Último factor: activar el aumento de datos (giros, zoom, brillo) sobre E_do02. Observado: val 0,8179 "
        "(-2,2 puntos), train baja a 0,8796 con 52 épocas. Se descarta: con el límite de paciencia y el "
        "modelo pequeño el aumento no compensa. Fin de la búsqueda: no hay un siguiente factor que mejore; "
        "la mejor es E_do02 y es la única evaluada en test."),
}

MOTIVOS_SEMILLAS = {
    "CNN_base": (
        "Para saber cuánto ruido hay entre ejecuciones se repite la CNN base (dropout 0,40, lr 1e-3, sin "
        "aumento) con las semillas 1337, 1338 y 1339 en la RTX 4070. Observado: val 0,7274 ± 0,0554 y test "
        "0,7557 ± 0,0387: la desviación es muy alta (val entre 0,679 y 0,788), así que una sola ejecución no "
        "basta para comparar variantes de esta CNN con diferencias de 2-3 puntos."),
    "ResNet18_T2": (
        "Fine-tuning de layer4+fc partiendo del extractor T1, sin aumento (misma configuración que "
        "transfer.py: Adam, lote 32, paciencia 10, máx. 30 épocas, lr 1e-3 en fc y 1e-4 en layer4). "
        "Observado: val 0,9321 ± 0,0027 y test 0,9355 ± 0,0042. Muy estable entre semillas."),
    "ResNet18_T3b": (
        "Lo mismo con aumento de datos desde el extractor T3. Observado: val 0,9312 ± 0,0063 y test "
        "0,9228 ± 0,0206 (la semilla 1338 dio 0,8992 en test). Conclusión: el aumento no mejora a T2 "
        "(val -0,1 puntos, test -1,3 puntos) y añade variabilidad; con solo 3 semillas no se puede asegurar "
        "que la diferencia sea significativa, pero tampoco hay evidencia de que ayude."),
}


def anadir(ruta, columna_clave, motivos):
    with open(ruta, newline="", encoding="cp1252", errors="replace") as f:
        filas = list(csv.DictReader(f))
    for fila in filas:
        fila["motivo"] = motivos[fila[columna_clave]]
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


anadir(ROOT / "informe" / "cnn_mejoras" / "resumen.csv", "prueba", MOTIVOS_MEJORAS)
anadir(ROOT / "informe" / "gpu_semillas" / "resumen.csv", "modelo", MOTIVOS_SEMILLAS)
print("ok")
