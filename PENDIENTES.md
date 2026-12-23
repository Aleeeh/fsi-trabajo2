# Estado de la práctica

La guía vigente es el [cierre global](informe/cierre/README.md). La memoria y las figuras de informe/ anteriores a esta rama se conservan como histórico.

## Implementado

- [x] Reparto versionado, deduplicación, revisión visual y opción de prueba externa.
- [x] Entrenamiento común sin test, semillas, curvas, mejor época, pesos y metadatos.
- [x] Variantes de regularización, aumento, selección por pérdida y modelo híbrido.
- [x] Selección por validación, predicción, matrices, F1 y ejemplos de aciertos y errores.
- [x] Pruebas automáticas y verificación breve en la RTX 4070.

## Serie v2 y cierre

- [x] Elegir el reparto interno v2.
- [x] Completar 27 entrenamientos y [analizar la validación](informe/v2/README.md).
- [x] Completar la [segunda ronda](informe/ronda2/README.md) y la [tercera](informe/ronda3/README.md).
- [x] Cerrar la [selección de T5](informe/cierre/README.md), semilla 1337, época 15.
- [x] Preparar la [memoria en LaTeX](memoria-latex/main.tex), el [PDF](memoria-latex/main.pdf) y el [cuaderno](Defensa.ipynb).
- [x] Unificar la selección, ensayar en validación y documentar los intervalos, la inferencia CPU/GPU y el alcance histórico.
- [ ] Confirmar el arranque en macOS, ensayar con fotos propias y acordar responsable y equipo entre ambos autores.
- [ ] Cuando se autorice, evaluar solo T5 en un único equipo, revisar errores y completar el capítulo 15, el resumen y las conclusiones.
- [ ] Revisar con el compañero y decidir cómo integrar esta rama con el PR original.
