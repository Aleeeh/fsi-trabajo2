# Auditoría final de FSI · Clasificación de flores

**Dictamen docente.** La práctica cumple los requisitos técnicos de la captura del profesor y aporta evidencia para los dos apartados opcionales. La defendería con T5 y sus 338 aciertos en 365 fotos. El mérito principal es que se puede seguir una decisión desde la hipótesis hasta la comparación que la justifica. La limitación principal es el alcance interno de la prueba. Antes de entregar queda comprobar el acceso a la versión que se comparta.

Revisión local posterior a la evaluación, sobre la base 030f8ad y los cambios de cierre. Fuentes de evaluación empleadas: captura del enunciado facilitada por el equipo, cuaderno docente citado en la memoria y práctica de instrumentos aportada como referencia. Las preferencias de presentación del otro trabajo no constituyen requisitos. No se asigna una calificación numérica sin baremo ni defensa oral.

## 1. Qué puntuaría y qué preguntaría

| Criterio | Evidencia en la [memoria](memoria-latex/main.pdf) | Juicio |
|---|---|---|
| PyTorch, CNN y entre 4 y 10 clases | Págs. 3–8. Cinco clases, CNN propia y ResNet18 | Cumplido. La tabla de la pág. 15 distingue Base del ejemplo docente |
| Exactitud orientativa por encima del 70 % | Págs. 14 y 17. Base 76,16 % en validación. T5 92,60 % en prueba | Cumplido. Solo hay una medición de prueba, de T5 |
| Mostrar ensayos, decisiones y límites del ajuste | Págs. 9–16 y 22. Tres rondas, 21 filas con dos controles repetidos, 19 configuraciones y 63 ejecuciones | Muy sólido. La ventaja sobre T4 y T7 equivale a tres aciertos netos en tres pasadas. Se justifica la parada sin proclamar un óptimo universal |
| Aumento frente a ausencia de aumento | Págs. 5, 9 y 12. Cuatro pares con cambio controlado. T5 frente a T6 gana 6, 3 y 6 aciertos | Muy sólido. El efecto es menor en T2 frente a T3b |
| Transferencia frente a la base | Págs. 8, 14 y 15. Base, extractor T1, ajuste T2 y T5 | Bien sustentado. La comparación T1–T2 permite aislar mejor el ajuste parcial. Base y T1 también difieren en resolución y arquitectura |
| Análisis de la generalización | Págs. 17–21. Matriz, errores ilustrados, sensibilidad, confianza, incertidumbre y nuevas hipótesis | Bien sustentado. Queda abierta la generalización fuera de esta colección |
| Capacidad de exponer y reproducir | [Cuaderno](Defensa.ipynb), [guía](GUIA_DEFENSA.md), [Flora](DEMO.md) y [diario](DIARIO_EXPERIMENTAL.md) | Preparado documentalmente. Falta valorar cómo argumentan ambos autores en directo |

## 2. Hallazgos por prioridad

**Acceso a los materiales.** El repositorio es público según la API de GitHub. La copia preparada para OneDrive incluye el informe, el código, T5, el dataset y las licencias. No requiere acceso al repositorio. La descarga automática del código de GitHub no incluye el dataset ni los pesos.

**Alta para la defensa · alcance de la prueba.** El reparto v2 separa los grupos y huellas registrados. Aun así, 355 de las 365 rutas de prueba coinciden por clase y nombre con carpetas históricas. Esto no demuestra identidad de contenido ni uso en T5. La expresión defendible es «prueba interna del protocolo v2». El bloqueo local tampoco certifica el estado de otros clones. Mantener el marcador y los informes.

**Media · cómo interpretar la caída.** La media del 96,26 % seleccionó la receta. Los pesos entregados pasaron del 96,16 % al 92,60 %. Al fijar las tasas de acierto de validación y cambiar solo la proporción de las clases, la estimación es 96,17 %. La caída se concentra dentro de las clases. El remuestreo posterior a la selección no cuantifica el sesgo de haber explorado 19 configuraciones. Evitar atribuir toda la diferencia al sobreajuste.

**Media · demostración.** Las cinco fotos incorporadas son de entrenamiento. Probar también fotos propias y una imagen ajena a las cinco clases. La rosa de la figura 6 es un error de alta confianza. Catorce de los 27 fallos presentan al menos un 90 % de confianza. Recordar que Flora siempre distribuye la puntuación entre cinco clases.

**Baja · organización.** Conservamos dos registros históricos de consola en la raíz y los documentos históricos. Algunos registros contienen caracteres de codificación antigua. Excluirlos del paquete mínimo de entrega. No incluir entornos, cachés, carpetas de entrenamiento, marcadores con rutas absolutas ni ZIP redundantes. La revisión de rutas personales en texto versionado no detectó rutas locales de usuario. Para la entrega se deben mantener las atribuciones de las imágenes.

**Resuelto en esta revisión.** Se corrigieron la interpretación de la rosa, referencias bibliográficas, el índice, el resumen, el texto de estado de la demo local y las dos guías que seguían recomendando un ensayo previo bloqueado después de la prueba. La [auditoría previa](AUDITORIA_DOCENTE.md) se conserva como registro histórico.

## 3. Comprobaciones y límites de la revisión

| Comprobación | Resultado |
|---|---|
| Manifiesto, grupos y ficheros de entrenamiento y validación | 2.922 / 365 / 365. Sin grupos o huellas registrados compartidos entre particiones |
| Cierre, pesos y trazabilidad | 63 ejecuciones, 87 fases, 22.995 predicciones de validación y 21 filas de anexo sin discrepancias. T5, semilla 1337, época 15 |
| Predicciones de prueba | 365 filas contrastadas con manifiesto, etiquetas, identidad del modelo e informe. 338 aciertos, F1 macro 92,50 %. Se usaron CSV guardados sin repetir la inferencia |
| Reproducción del análisis | [Análisis final](analisis_final.py) e [intervalos de validación](intervalos_validacion.py) ejecutados con una copia aislada de informes y manifiesto, sin pesos ni imágenes. Los 27 fallos se regeneran idénticos |
| Código y defensa | 12 pruebas automatizadas superadas. La integración usa un conjunto sintético temporal. Las ocho celdas de código del cuaderno se ejecutaron con IPython |
| Figuras y documento | Revisión visual de curvas, matrices, ejemplos, tabla por semilla, índice y secciones finales. ZIP de 23 archivos recompilado en limpio con Tectonic, 23 páginas con el mismo texto que el PDF local |
| Entornos | Windows revisado aquí. El equipo confirmó el funcionamiento de la versión anterior de Flora en Mac. No se probó la versión revisada en otro Mac ni se verificó el acceso del profesor |

### Para repetir la comprobación sin abrir el test

Desde la raíz, con las dependencias instaladas, ejecutar `python analisis_final.py` y `python intervalos_validacion.py`. El primer comando reconstruye `informe/final/errores.csv`. El resto de los informes originales se conserva. Los cálculos de la pág. 19 utilizan la sensibilidad por clase sin redondear.

## 4. Comparación con la práctica de referencia

La memoria de instrumentos, de 19 páginas, explica bien la progresión entre 24 ensayos principales, permite seguir la reducción de parámetros y muestra el coste CPU/GPU. Nuestra memoria añade tres semillas, dos controles repetidos, cuatro comparaciones de aumento y una prueba interna tras la selección. Los problemas y los conjuntos son diferentes. El 97,66 % de validación de VGG16 del compañero no mide la misma tarea que el 92,60 % de prueba de T5.

En nuestra pág. 15 se mide **inferencia por lotes** con tensores preparados. El factor 41,9 corresponde al equipo local y no se puede comparar directamente con la aceleración de entrenamiento del otro trabajo. En una defensa breve escogería tres ejemplos del diario y dejaría la tabla completa para preguntas.

## 5. Preguntas decisivas de la defensa

1. **¿Por qué no escogisteis la semilla con 352 aciertos?** La semilla de entrega estaba fijada. Elegirla a posteriori introduciría otra decisión basada en la misma validación.
2. **¿Qué demuestra el cálculo del 96,17 %?** Cambiar únicamente los pesos relativos de las clases apenas mueve la exactitud. No mide la dificultad visual dentro de cada clase.
3. **¿Qué cambia al pasar de T1 a T2?** Se ajusta el último bloque además del clasificador. En validación la media mejora 2,65 puntos sin aumento.
4. **¿Cómo puede fallar una predicción del 100 %?** La puntuación softmax expresa preferencia entre las salidas disponibles. En la primera foto de la figura 6 se conserva la etiqueta rosa y se contabiliza el error.
5. **¿Cómo comprobaríais que una nueva técnica mejora el sistema?** Comparación por grupos en desarrollo, criterio fijado antes de evaluar y una colección externa inédita. No reutilizar el resultado de prueba para elegir otra receta.
