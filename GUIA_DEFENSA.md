# Ensayo de defensa · Carlos Ortiz Viera y Alejandro Bolaños Briganty

**Objetivo.** Explicar por qué elegimos T5 y dónde acaba la evidencia. La demostración acepta fotos propias. La reserva v2 queda fuera de esta sesión.

## Preparación

- Abrir [la memoria](memoria-latex/main.pdf) y [el cuaderno](Defensa.ipynb) desde la raíz del repositorio. El cuaderno incluye resultados visibles sin ejecutar nada. Para repetirlo, usar un kernel Python con IPython y conservar las carpetas `auditoria`, `informe` y el módulo `comparar_rondas.py`. Ejecutar todas las celdas en orden.
- En la copia con los pesos T5 y el reparto v2, ejecutar `python ensayo_validacion.py`. Comprobar 351/365, F1 macro 96,07 % de esa semilla y coincidencia de las 365 predicciones. La [selección global](informe/cierre/seleccion_global.json) identifica el modelo. El ensayo solo procesa validación.
- Para reproducir la tabla de intervalos basta `python intervalos_validacion.py` con NumPy y los CSV versionados. La medición opcional `python ensayo_validacion.py --medir` requiere los datos de validación y guarda tiempos nuevos fuera de los informes originales.
- En Mac, descomprimir el paquete de Flora y abrir **Abrir Flora.command**. Seguir [DEMO.md](DEMO.md) para Python y permisos. Probar primero la margarita incluida y luego una misma foto propia en ambos equipos. Anotar versión de macOS, chip, primera clase, porcentajes y cualquier diferencia. El ZIP de la demo se puede usar sin el cuaderno.
- Preparar una foto propia por clase y otra de un objeto, sin buscar solo aciertos. Evitar cualquier imagen del reparto reservado y sus copias. Los ejemplos incluidos en Flora proceden del entrenamiento. La detección por huella solo cubre archivos idénticos.

## Guion de siete minutos

| Tiempo | Evidencia | Idea que defender |
|---|---|---|
| 0–1 min | Pág. 4 y primera celda | De 3.670 originales a 3.652. Separación de grupos en v2. Las 355 coincidencias de ruta históricas limitan la independencia que podemos afirmar |
| 1–2 min | Págs. 6 y 9 | Base adapta el ejemplo docente. La pérdida de validación de E_do02 sube de 0,579 a 0,843 mientras baja la de entrenamiento. Se recupera la mejor época |
| 2–3 min | Págs. 12 y 14 | El aumento mejora la CNN 3,38 puntos. Al retirarlo de T5 se pierden 6, 3 y 6 aciertos |
| 3–4 min | Págs. 13 y 15 | El ajuste parcial mejora el extractor. Los tulipanes concentran 19 de 41 errores acumulados. Distinguir coste de entrenamiento e inferencia |
| 4–5 min | Págs. 16 y 17 | T5 gana por media. La diferencia respecto a T4 y T7 es pequeña. La semilla prefijada obtuvo 351, aunque otra obtuvo 352 |
| 5–7 min | Flora | Probar una foto propia y un objeto. Explicar por qué el clasificador reparte el 100 % incluso si no hay una flor |

## Preguntas para practicar entre los dos

1. **¿Por qué ResNet18?** Permite comparar el extractor de ImageNet congelado con el ajuste de su último bloque. T1 frente a T2 separa mejor ese cambio que comparar directamente Base con T5.
2. **¿Por qué detenerse?** Las últimas variantes cambian pocos aciertos y seguir seleccionando sobre la misma validación puede adaptar las decisiones a esas fotos. Ningún ensayo demuestra un óptimo universal.
3. **¿Por qué T5 si T7 tiene menor pérdida?** Se eligió por exactitud media. El suavizado cambia las probabilidades y la cobertura a alta confianza. Haría falta estudiar calibración para interpretar las puntuaciones como frecuencias.
4. **¿Qué mide el 96,26 %?** La media de tres semillas sobre la misma validación. El archivo seleccionado alcanza 96,16 %. Su resultado sobre la reserva aún se desconoce.
5. **¿Qué pasa si baja el resultado final?** Se publica y se analizan los errores. Se mantiene la decisión cerrada. Un nuevo ciclo de ajustes requeriría otra evaluación independiente.

## Coordinación pendiente

Antes de cualquier evaluación definitiva, confirmar entre ambos autores el historial de las demás copias y registrar responsable, equipo y fecha en el diario. El marcador es local. Conservar cualquier salida parcial y aclarar el incidente si se interrumpe la ejecución. Ver [protocolo del cierre](informe/cierre/README.md).
