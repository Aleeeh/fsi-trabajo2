# Auditoría docente previa a la evaluación final

> **Documento histórico.** Las observaciones describen la versión auditada. Las correcciones y comprobaciones posteriores están en las entradas 13–16 del [diario](DIARIO_EXPERIMENTAL.md). Para ejecutar el proyecto, seguir la [guía vigente](GUIA_DEFENSA.md).

**Carlos Kilian Ortiz Viera y Alejandro Bolaños Briganty** · FSI · Revisión local de `3867b19` · Rama `mejora/cnn-reproducible`

**Dictamen provisional.** El proyecto demuestra un proceso experimental sólido y cumple los requisitos técnicos de la captura. Mantendría T5 y cerraría los entrenamientos. Antes de evaluar, pediría precisar qué independencia tiene la reserva, unificar el modelo usado en la defensa y ensayar el procedimiento en validación. La nota dependerá también de la exposición y de la entrega final. El enunciado facilitado carece de baremo numérico.

Todo porcentaje de rendimiento de este informe procede de **validación**. No se han abierto las fotografías de prueba ni se ha ejecutado la evaluación definitiva. Para examinar el reparto se usaron los metadatos del manifiesto y nombres históricos. El trabajo del compañero se usó como referencia de presentación y argumentación.

## 1. Qué evaluaría con el enunciado delante

| Criterio del profesor | Evidencia verificable | Valoración |
|---|---|---|
| CNN en PyTorch, entre 4 y 10 clases | CNN propia y ResNet18. Margarita, diente de león, rosa, girasol y tulipán. Memoria, pp. 4–8 | Cumplido |
| Exactitud ideal superior al 70 % | Base 76,16 %, E_aug 83,65 %, T5 96,26 % | Superado en validación. El 70 % es orientativo |
| Justificar el proceso y cuándo se agotan las mejoras | Tres rondas, diario, curvas, errores y anexo por semilla. Memoria, pp. 9–16 | Muy sólido. Explicitar el criterio de parada de la búsqueda |
| Aumento frente a ausencia de aumento | Cuatro comparaciones emparejadas, incluida la retirada del aumento en T5 | Punto fuerte. Mostrar también los efectos pequeños |
| Transferencia frente al modelo base | Base, extractor congelado, ajuste parcial y variantes | Comparación presente. Aclarar la correspondencia de Base con el ejemplo docente |

La expresión «mi modelo base» admite más de una lectura. Añadiría una tabla breve con las capas, resolución, optimizador y cambios respecto al ejemplo del profesor. Si se adaptó, identificar qué se conservó y por qué. La captura por sí sola no acredita una réplica exacta ni exige una comparativa de hardware.

## 2. Qué he podido comprobar

- **Datos.** De 3.670 originales quedan 3.652 tras 16 exclusiones por duplicación y 2 por conflicto. Hay 2.922 imágenes de entrenamiento, 365 de validación y 365 reservadas. Comprobé los ficheros de entrenamiento y validación y la separación de grupos y hashes registrados en [el manifiesto](auditoria/manifest.csv).
- **Duplicados.** [prepare_data.py](prepare_data.py) compara los bytes del archivo mediante SHA-256. El análisis visual adicional usa luminancia a 32 × 32 y umbral 0,955. La revisión distinguió 3 pares exactos, 14 visuales y 2 distintos. Pares detectados e imágenes excluidas cuentan cosas diferentes. El método puede omitir recortes, reencuadres o tomas próximas.
- **Experimentos.** 21 filas por ronda y configuración en total, con dos controles repetidos, dan 19 configuraciones distintas y 63 ejecuciones. Revisé los hashes de los pesos, los historiales de 87 fases, las mejores épocas, la parada temprana y la presencia de curvas. Los controles E_aug y T3b se cuentan una sola vez en la [clasificación global](informe/comparacion.csv).
- **Resultados.** Las 22.995 predicciones guardadas corresponden a 63 pasadas sobre las mismas 365 imágenes. Recalculé aciertos y métricas de clasificación. Las 21 filas del anexo coinciden con los registros, incluidas semillas, medias, desviaciones y tiempos. No volví a entrenar los modelos.
- **Reproducción independiente.** Al cargar T5, semilla 1337, época 15, sobre validación, se reprodujeron los 351 aciertos y las predicciones y confianzas guardadas. Pasaron 10 pruebas automatizadas de cierre, demo y flujo de trabajo. El ejercicio de integración utiliza datos sintéticos.
- **Documentos.** Revisé la [memoria de 17 páginas](memoria-latex/main.pdf), sus fuentes, el paquete LaTeX y el cuaderno de defensa. Los 19 archivos del paquete coinciden con las fuentes revisadas. Queda por ensayar desde una instalación limpia en el Mac de la defensa.

## 3. Hallazgo principal sobre la reserva

De las 365 rutas de prueba de v2, **355 (97,26 %) coinciden por clase y nombre de archivo con rutas de desarrollo anteriores**. Comparé cada ruta con los nombres presentes en las carpetas antiguas, sin leer las fotografías.

| Proyecto histórico | Coincidencias en entrenamiento | Coincidencias en validación |
|---|---:|---:|
| fsi-trabajo2 | 285 | 39 |
| wt_transfer_gpu | 244 | 38 |

Los proyectos se solapan. Las 355 coincidencias son la unión sin repetir rutas. Esta comprobación no demuestra igualdad de bytes, uso efectivo en una ejecución concreta ni exposición de T5. Tampoco acredita que las 10 rutas restantes sean inéditas. En las particiones actuales no encontré cruces de hashes o grupos registrados. La limitación afecta a lo que se puede afirmar sobre el historial completo del proyecto.

**Redacción propuesta para la p. 4 o la p. 15**

> Reservamos 365 imágenes para evaluar una sola vez el modelo seleccionado en el protocolo v2. Al revisar los repartos anteriores encontramos 355 coincidencias de clase y nombre de archivo con sus carpetas de entrenamiento o validación. Por ello, limitamos la afirmación de independencia al proceso de ajuste y selección de v2. La generalización a fotografías de procedencia nueva requeriría una evaluación externa.

Mantendría el reparto fijado. Eliminar coincidencias ahora dejaría un subconjunto pequeño y sesgado. Si se quisiera sostener una afirmación de independencia respecto de toda la historia, habría que reunir otra colección de procedencia documentada y fijar su protocolo antes de conocer sus resultados.

## 4. Qué dicen las curvas y los resultados

### ¿Mereció la pena modificar las imágenes?

| Sin aumento | Con aumento | Media sin | Media con | Cambio en puntos porcentuales |
|---|---|---:|---:|---:|
| E_do02 | E_aug | 80,27 % | 83,65 % | +3,38 |
| T1 | T3 | 92,51 % | 92,97 % | +0,46 |
| T2 | T3b | 95,16 % | 95,34 % | +0,18 |
| T6 | T5 | 94,89 % | 96,26 % | +1,37 |

Las transformaciones aleatorias se aplican al entrenamiento. Validación mantiene un preprocesado determinista. La comparación más convincente para defender el modelo elegido es T6 frente a T5. Con aumento se ganan 6, 3 y 6 aciertos netos en las tres semillas. El beneficio depende de la receta. Los 0,18 puntos de T2 a T3b equivalen a solo dos aciertos netos entre las tres pasadas.

### ¿Cuánto pesa la ventaja del ganador?

Calculé la diferencia de acierto por fotografía, promediando primero las tres semillas. Remuestreé con reemplazo 365 fotografías emparejadas en 10.000 réplicas y tomé los percentiles 2,5 y 97,5. Usé NumPy, generador default_rng con semilla 1337, índices int32 y rutas ordenadas. Los cambios se calculan antes de redondear.

| T5 frente a | Diferencia media en puntos | Intervalo descriptivo del 95 % | Fallos corregidos / aciertos perdidos por T5 en las tres pasadas |
|---|---:|---:|---:|
| T6 | +1,37 | +0,27 a +2,56 | 22 / 7 |
| T3b | +0,91 | −0,18 a +2,10 | 21 / 11 |
| T4 | +0,27 | −0,55 a +1,19 | 17 / 14 |
| T7 | +0,27 | −0,91 a +1,55 | 17 / 14 |

Son intervalos exploratorios condicionados a estas semillas y a una validación ya utilizada para elegir modelos. No corrigen la selección múltiple ni predicen la exactitud futura. La desviación de 0,16 puntos de T5 solo mide variación entre semillas. Tratar las 1.095 predicciones como fotografías independientes exageraría la precisión.

**Decisión defendible.** T5 obtiene 96,26 % de media y 96,21 % de F1 macro. T4 y T7 alcanzan 95,98 %. La diferencia de tres aciertos netos en tres pasadas basta para aplicar la regla de selección. La evidencia es insuficiente para afirmar superioridad clara sobre ambos. Se conservó la primera semilla prefijada, con 351/365 (96,16 %), aunque la tercera llegó a 352. No confundir la media de la receta con el resultado del archivo que usará la demo.

### Qué señalaría en las gráficas durante la defensa

Empezaría por la CNN propia de la p. 9. En E_do02 la pérdida media de validación subió de 0,579 en su mínimo a 0,843 al terminar, mientras la de entrenamiento seguía bajando. Esta divergencia apunta a sobreajuste tardío y explica por qué se recuperan los mejores pesos y se prueba el aumento. Con E_aug las tres semillas mejoraron en 1,92, 3,56 y 4,66 puntos. Es un ejemplo completo del razonamiento que pide el profesor.

1. **Transferencia.** Base → T1 gana 16,35 puntos. Cambian arquitectura, preentrenamiento y resolución de 150 a 224. Para explicar el ajuste parcial resulta más limpio comparar T1 con T2, que gana 2,65 puntos. T1 cuesta unos 123 s frente a 438 s de T5 en el equipo medido.
2. **Tasa de aprendizaje.** En T7 los mejores pesos aparecieron en las épocas 8, 12 y 7. Las primeras reducciones llegaron en 12, 18 y 11. El programador actuó después de los pesos elegidos, lo que explica la coincidencia con T_smooth. Señalar estos puntos en la curva evita atribuir al programador una mejora que no se observa.
3. **Confianza.** T7 tiene menor pérdida media que T5 (0,187 frente a 0,213). Entre predicciones con confianza de al menos 90 %, T7 falla 2 de 756 y T5 falla 22 de 1.030. T7 también deja más casos por debajo del umbral. Esta comparación no demuestra calibración. Mantendría el criterio fijado y presentaría los porcentajes de la demo como puntuaciones softmax.
4. **Errores.** En las tres pasadas de T5, el tulipán concentra 19 de 41 errores y recupera 221 de 240 casos (92,08 %). Siete imágenes fallan en las tres semillas, cuatro de tulipanes. En la p. 13 mostraría un error persistente y otro que cambia con la semilla. Una explicación sobre fondo o encuadre es una hipótesis hasta comprobarla.

**Por qué parar.** Se ha explorado capacidad, regularización, aumento, transferencia y ajuste de la tasa. Las variantes próximas cambian muy pocos aciertos y seguir eligiendo sobre las mismas 365 fotografías aumenta el riesgo de adaptar las decisiones a validación. Esta es una justificación de parada con el presupuesto actual. No se puede demostrar un óptimo universal.

## 5. Comparación con la práctica de referencia

Fuente consultada dentro de los ZIP facilitados, *Memoria Practica 2.pdf* de 19 páginas, cuaderno y estructura de datos y pesos. La práctica trata seis instrumentos, con 856 imágenes de entrenamiento y 214 de validación. Sus porcentajes no son directamente comparables con los de flores.

| Aspecto | Referencia | Qué llevaría a nuestra defensa |
|---|---|---|
| Hilo experimental, pp. 11–14 | 24 ensayos principales, 21 de CNN. De 62,62 % a 78,97 % con la CNN | Elegir tres decisiones y explicar problema, cambio, resultado y decisión. Dejar las 21 filas completas para preguntas |
| Eficiencia | De 10.637.126 a 684.422 parámetros. En p. 16 compara CPU y GPU a igual configuración, 4,37 veces de aceleración | Mostrar parámetros entrenables y duración junto a la ganancia. Evitar extrapolar tiempos a Mac. Medir CPU y GPU es opcional |
| Transferencia, p. 18 | VGG16 congelada 97,20 % y ajustada 97,66 %, un acierto adicional de 214 | Traducir las diferencias pequeñas a número de fotos y distinguir entre ajuste parcial y extractor |
| Errores, p. 15 | Análisis por clase | Usar la matriz y ejemplos de la p. 13, indicando cuándo se agregan semillas |
| Evaluación, p. 19 | Una semilla y sin prueba independiente documentada | Nuestras tres semillas y la reserva v2 aportan información adicional. Declarar su alcance histórico |

## 6. Reproducibilidad y orden de trabajo

| Prioridad | Acción | Cómo darla por cerrada |
|---|---|---|
| Alta | Precisar la exposición histórica en memoria y diario | La redacción diferencia el protocolo v2 de las carpetas antiguas |
| Alta | Alinear consola, demo y documentación | Las tres vías apuntan al hash de [selección global](informe/cierre/seleccion_global.json) |
| Alta | Coordinar una única ejecución entre los dos autores | Confirmar que ninguna otra copia ha utilizado la reserva. Designar equipo y responsable y comprobar espacio, permisos y salidas con validación |
| Media | Identificar la relación entre Base y el ejemplo docente | Se pueden explicar las modificaciones capa a capa y defender las comparaciones |
| Media | Ensayar el cuaderno y la demo en el Mac | Desde una copia limpia se cargan los pesos, se ejecutan las celdas y una misma foto externa devuelve el mismo orden de clases, salvo posibles empates numéricos |
| Después de la evaluación | Cerrar memoria, diario y entrega | Incluir resultado de la ejecución fijada, F1 macro, matriz, métricas por clase, errores, diferencia respecto a 351/365 y limitaciones. Regenerar PDF y ZIP |

**Riesgo concreto de consola.** [predict.py](predict.py) toma por defecto SERIES de [exp_comun.py](exp_comun.py), que apunta a la primera ronda y selecciona T3b. La demo usa T5. En la copia local con los pesos instalados, usar `python predict.py foto.jpg --root outputs/ronda2`. Revisar las instrucciones históricas antes de proyectarlas. El [cierre](informe/cierre/README.md) es la referencia actual.

**Control de una sola ejecución.** [evaluate.py](evaluate.py) comprueba el hash cuando encuentra el cierre global para el mismo manifiesto. El marcador local se crea antes de procesar los lotes. Una interrupción podría dejarlo creado sin resultados completos. Conservar registros y diagnosticar cualquier incidencia antes de decidir cómo proceder. El marcador no coordina otras copias del repositorio. En la copia revisada no estaba presente.

**Demo.** Las cinco fotos incluidas proceden del entrenamiento. Son útiles para comprobar la interfaz. Preparar además fotos propias externas sin seleccionar solo aciertos y una imagen ajena a las cinco clases. La aplicación siempre reparte la probabilidad entre cinco opciones. El filtro por hash protege frente a archivos idénticos y puede dejar pasar una copia recodificada. Mantener la carpeta reservada fuera de la demostración. El cuaderno de defensa depende de los informes y módulos del repositorio.

## 7. Preguntas de defensa

- **¿Por qué no escogisteis la semilla de 352 aciertos?** La semilla de entrega estaba fijada de antemano. Elegimos la configuración por media, con desviación y nombre como desempates.
- **¿Qué prueba que aumentar ayuda?** Al retirar solo el aumento de T5 perdimos aciertos en las tres semillas. Otras recetas muestran ganancias menores.
- **¿Un 96 % en pantalla significa que acertará 96 de cada 100 veces?** Esa interpretación exigiría comprobar calibración en casos comparables. La demo muestra confianza relativa entre cinco salidas.
- **¿Puede haber fotos vistas antes?** Hay coincidencias de rutas históricas. En v2 se separaron los grupos detectados antes de entrenar y se reservó la prueba durante la selección.
- **¿Qué haríais si el resultado final baja?** Publicar el valor observado, cuantificar la diferencia y analizar errores. Cualquier desarrollo posterior requeriría una nueva evaluación independiente.
- **¿Qué aporta vuestra CNN si gana ResNet18?** Establece un punto de partida reproducible, permite medir aumento y regularización desde cero y cuantifica el beneficio y el coste de cambiar de estrategia.

**Recomendación final.** Mantener T5, corregir las tres prioridades altas y reservar la evaluación para cuando ambos autores hayan confirmado el procedimiento. La mejora más valiosa para la defensa es explicar con precisión qué se comparó y qué conclusiones admite cada comparación.
