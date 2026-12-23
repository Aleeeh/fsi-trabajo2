# Estado de la práctica

La guía vigente es [ROADMAP.md](ROADMAP.md). La memoria y las figuras de informe/ anteriores a esta rama se conservan como histórico.

## Implementado

- [x] Reparto versionado, deduplicación, revisión visual y opción de prueba externa.
- [x] Entrenamiento común sin test, semillas, curvas, mejor época, pesos y metadatos.
- [x] Variantes de regularización, aumento, selección por pérdida y modelo híbrido.
- [x] Selección por validación, predicción, matrices, F1 y ejemplos de aciertos y errores.
- [x] Pruebas automáticas y verificación breve en la RTX 4070.

## Serie v2 y cierre

- [x] Elegir el reparto interno v2.
- [x] Completar 27 entrenamientos y [analizar la validación](informe/v2/README.md).
- [x] Probar una tasa menor y las demás variantes de [la segunda ronda](informe/ronda2/README.md). T5 lidera la validación. La selección sigue abierta.
- [ ] Cerrar la selección, evaluar una vez y documentar el alcance de las conclusiones.
- [ ] Añadir resultados, figuras con créditos, errores y limitaciones a MEMORIA.md. Exportar el PDF de entrega.
- [ ] Revisar con el compañero y decidir cómo integrar esta rama con el PR original.
