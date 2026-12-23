# Ensayo de defensa · Carlos Kilian Ortiz Viera y Alejandro Bolaños Briganty

**Objetivo.** Explicar por qué elegimos T5 y dónde acaba la evidencia. La demostración acepta fotos propias. La reserva v2 queda fuera de esta sesión.

## Preparación

- Abrir [la memoria](memoria-latex/main.pdf) y [el cuaderno](Defensa.ipynb) desde la raíz del repositorio. El cuaderno incluye resultados visibles sin ejecutar nada. Para repetirlo, usar un kernel Python con IPython y conservar las carpetas `auditoria`, `informe` y el módulo `comparar_rondas.py`. Ejecutar todas las celdas en orden.
- Desde la raíz, ejecutar `python analisis_final.py` para revisar los resultados guardados sin evaluar otra vez.
- Para reproducir los intervalos de validación, usar `python intervalos_validacion.py`. Los tiempos de inferencia ya están guardados en informe/cierre/inferencia.json.
- En Mac, descomprimir el paquete de Flora y abrir **Abrir Flora.command**. Seguir [DEMO.md](DEMO.md) para Python y permisos. Probar primero la margarita incluida y luego una misma foto propia en ambos equipos. Anotar versión de macOS, chip, primera clase, porcentajes y cualquier diferencia. El ZIP de la demo se puede usar sin el cuaderno.
- Preparar una foto propia por clase y otra de un objeto, sin buscar solo aciertos. Evitar cualquier imagen del reparto reservado y sus copias. Los ejemplos incluidos en Flora proceden del entrenamiento. La detección por huella solo cubre archivos idénticos.

## Guion de siete minutos

| Tiempo | Evidencia | Idea que defender |
|---|---|---|
| 0–1 min | Pág. 4 y primera celda | De 3.670 originales a 3.652. Separación de grupos en v2. Las 355 coincidencias de ruta históricas limitan la independencia que podemos afirmar |
| 1–2 min | Págs. 6 y 9 | Base adapta el ejemplo docente. La pérdida de validación de E_do02 sube de 0,579 a 0,843 mientras baja la de entrenamiento. Se recupera la mejor época |
| 2–3 min | Págs. 12 y 14 | El aumento mejora la CNN 3,38 puntos. Al retirarlo de T5 se pierden 6, 3 y 6 aciertos |
| 3–4 min | Págs. 13 y 15 | El ajuste parcial mejora el extractor. Los tulipanes concentran 19 de 41 errores acumulados. Distinguir coste de entrenamiento e inferencia |
| 4–5 min | Págs. 16–19 | Elegimos T5 por media. La misma semilla pasa de 351 a 338 aciertos. La proporción de las clases apenas explica la caída. Mostrar la rosa clasificada como tulipán |
| 5–7 min | Flora | Probar una foto propia y un objeto. Explicar por qué el clasificador reparte el 100 % incluso si no hay una flor |

## Preguntas para practicar entre los dos

1. **¿Por qué ResNet18?** Permite comparar el extractor de ImageNet congelado con el ajuste de su último bloque. T1 frente a T2 separa mejor ese cambio que comparar directamente Base con T5.
2. **¿Por qué detenerse?** Las últimas variantes cambian pocos aciertos y seguir seleccionando sobre la misma validación puede adaptar las decisiones a esas fotos. Ningún ensayo demuestra un óptimo universal.
3. **¿Por qué T5 si T7 tiene menor pérdida?** Se eligió por exactitud media. El suavizado cambia las probabilidades y la cobertura a alta confianza. Haría falta estudiar calibración para interpretar las puntuaciones como frecuencias.
4. **¿Qué mide el 96,26 %?** La media de validación de tres semillas. La semilla elegida obtuvo 96,16 % en validación y 92,60 % en prueba.
5. **¿Por qué baja el resultado?** La dificultad de las escenas y la selección repetida sobre validación pueden influir. No se puede atribuir toda la diferencia a sobreajuste.

## Resultado para la defensa

Mostrar las páginas 17–21. Hubo 338 aciertos, 27 errores y siete rosas clasificadas como tulipanes. Explicar por qué la confianza no garantiza el acierto. La evaluación ya se realizó.
