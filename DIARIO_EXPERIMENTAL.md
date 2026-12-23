# Diario experimental · Clasificación de flores

Reconstrucción a partir de la [memoria histórica](MEMORIA.md), la [auditoría](auditoria/dataset.json), el [protocolo](ROADMAP.md) y el [análisis de validación](informe/v2/README.md). Las entradas siguen el orden de las decisiones. La primera ronda corresponde al commit `e0cc301`. El apartado 12 registra el [cierre de T5](informe/cierre/README.md). Los apartados 17–19 documentan la prueba interna completada y su análisis.

## 1. Del primer prototipo a la CNN de cuatro bloques · 14–19 de diciembre de 2026

**Problema.** Tras el prototipo en Keras y la migración a PyTorch, la referencia rondaba el 74 % en entrenamiento y el 72 % en validación. La proximidad de ambas cifras motivó probar una red con más capacidad.

**Pruebas.** En el reparto antiguo y con la semilla 1337 se duplicaron los filtros, se añadió un cuarto bloque y se redujo el dropout de 0,40 a 0,20. La exactitud de validación avanzó del 75,00 % al 78,53 %, 81,52 % y 83,97 %, respectivamente.

**Decisión.** Conservar esa arquitectura como E_do02. BatchNorm, los cambios de tasa de aprendizaje, el dropout de 0,50 y el aumento no superaron sus referencias en aquella secuencia. El 81,79 % con aumento era un resultado de una sola semilla. Volvimos a probarlo al cambiar el protocolo.

## 2. Por qué repetimos los entrenamientos · Revisión del reparto

**Problema.** Solo 42 de 367 rutas de prueba coincidían entre dos repartos. Había escenas compartidas entre particiones y se había consultado el test histórico durante el desarrollo. Comparar directamente esos resultados podía inducir a error.

**Decisión.** Excluir dos imágenes con etiquetas contradictorias y 16 copias redundantes. Fijar [un manifiesto común](auditoria/manifest.csv) con 2.922 imágenes de entrenamiento, 365 de validación y 365 de prueba. Usar el reparto interno disponible. Parte de las fotos ya se conocía, por lo que la prueba interna tendrá esa limitación.

**Control.** Reiniciar las CNN desde cero y las ResNet18 desde ImageNet. Usar las semillas 1337, 1338 y 1339 para medir variabilidad. Mantener el primer máximo de exactitud de validación por fase con paciencia de diez épocas. El aumento se aplica solo al entrenamiento.

## 3. Capacidad y sobreajuste · Serie v2

**Hipótesis.** La mayor capacidad de E_do02 podría mejorar la clasificación a costa de memorizar ejemplos.

**Resultado.** La base obtuvo 76,16 ± 1,26 % y E_do02 alcanzó 80,27 ± 2,96 %. En E_do02 la pérdida de entrenamiento siguió cayendo mientras la de validación repuntaba. La distancia media entre exactitud de entrenamiento y validación fue de 8,48 puntos.

**Decisión.** Usar E_do02 como referencia para las pruebas de regularización. En esta comparación cambian varios factores a la vez, así que los 4,11 puntos de mejora no se pueden atribuir solo a la profundidad.

## 4. Cómo regularizar la CNN propia

**Prueba.** Cambiar por separado el weight decay o las transformaciones de E_do02. El aumento combina volteo horizontal, rotación, zoom y ajustes de brillo y contraste.

| Variante | Validación media ± desviación | Lectura |
|---|---:|---|
| WD4 · 0,0001 | 79,54 ± 4,45 % | Cayó al 74,52 % con la semilla 1339. |
| WD3 · 0,001 | 80,00 ± 0,27 % | Estable, con 46 fotos falladas en las tres semillas. |
| E_aug | 83,65 ± 1,61 % | Mejoró las tres semillas y dejó 34 fallos persistentes. |

**Decisión.** Adoptar E_aug como referencia de CNN propia. La evidencia de tres semillas sobre el reparto actual cambió la conclusión histórica. Los máximos llegaron en las épocas 50, 37 y 47, lo que respalda mantener la parada temprana con margen suficiente.

## 5. Qué aporta ajustar ResNet18

**Prueba.** Comparar el extractor congelado y el ajuste parcial de layer4, con y sin aumento. Mantener BatchNorm congelada y usar tasas de 0,001 en la cabeza y 0,0001 en layer4.

| Configuración | Sin aumento | Con aumento |
|---|---:|---:|
| Extractor | T1 · 92,51 ± 0,79 % | T3 · 92,97 ± 0,42 % |
| Ajuste parcial | T2 · 95,16 ± 0,32 % | T3b · 95,34 ± 0,27 % |

**Resultado.** El ajuste aporta 2,65 y 2,37 puntos respectivamente. T3b suma dos aciertos más que T2 en 1.095 predicciones sobre 365 fotos repetidas. El intervalo exploratorio de la diferencia va de −1,19 a +1,64 puntos. T2 tarda 227 segundos de media y T3b, 366.

**Decisión provisional.** T3b encabeza la clasificación por media. Conservar T2 como referencia de coste y evitar afirmar que el aumento siempre mejora ResNet18. [Comparaciones por foto](informe/v2/comparaciones.csv).

## 6. Revisión de errores y criterio de cierre

**Observación.** En T3b, los mínimos de pérdida llegaron en las épocas 5, 2 y 6 y los máximos de exactitud en 14, 13 y 8. De 51 fallos acumulados, 24 tuvieron confianza de al menos el 90 %. Cinco de las diez [fotos falladas siempre](informe/v2/persistentes.jpg) son tulipanes.

**Decisión.** Mantener las fotos difíciles. Revisar la procedencia de etiquetas dudosas sin usar el acierto del modelo para decidirlas. Mantener el criterio acordado de mayor media de validación, desempate por menor desviación y después por nombre. Usar la semilla prefijada 1337 del modelo elegido para una sola prueba coordinada por el equipo.

## 7. Propuestas al terminar la primera ronda

| Prioridad | Cambio frente a la referencia | Motivo |
|---|---|---|
| Alta · T4 | T3b con tasa de layer4 de 0,00003 | Comprobar si se reducen las oscilaciones y los errores de alta confianza. |
| Alta · E_aug_wd | E_aug con weight decay de 0,001 | Comprobar si la estabilidad de WD3 se conserva al combinarlo con el aumento. |
| Media · T5 | Añadir ReduceLROnPlateau | Estudiar si bajar la tasa ante un estancamiento ayuda al ajuste. |
| Media · E_aug_bn | Añadir BatchNorm a E_aug | Reevaluar su efecto bajo el nuevo protocolo y con aumento. |
| Opcional · Hybrid | Combinar la rama propia con ResNet18 | Comprobar si las características se complementan. Solo se verificó la ejecución breve. |

Antes de añadir una variante, registrar la hipótesis, el cambio aislado, la versión del código y el criterio de comparación. Conservar las tres semillas y separar las series incompatibles. Al terminar, anotar métricas, limitaciones, decisión y enlaces a los artefactos.

[Curvas por semilla](informe/v2/curvas.md) · [Diagnóstico por ejecución](informe/v2/diagnostico.csv) · [Pesos](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/entrenamiento-v2-27)

## 8. Segunda ronda · Plan previo al entrenamiento

[Seguimiento por semilla](informe/ronda2/README.md). Las diez comprobaciones breves en la RTX 4070 y las cinco pruebas de software con imágenes sintéticas pasaron. Se excluyen del análisis. El resumen se regenera con `python resumen_ronda2.py`.

Se repiten E_aug y T3b con el código actualizado para controlar la reproducibilidad. Se comparan ocho variantes con semillas 1337, 1338 y 1339, lote 32 y dos trabajadores sobre el mismo reparto v2. Se reserva el test y se mantiene el criterio del apartado 6. Superar el 85 % con CNN y el 96 % con ResNet18 son objetivos exploratorios. No se modificarán las semillas ni el reparto en función de los resultados.

- Frente a E_aug se prueban por separado E_aug_wd, E_aug_bn, E_crop (recorte aleatorio del 80–100 % del área en lugar del redimensionado para variar encuadres) y E_erase (probabilidad 25 % de ocultar entre el 2 y el 12 % del área para tolerar oclusiones). Los dos últimos podrían ocultar flores pequeñas.
- Frente a T3b se prueban T4, T5 y T_smooth. Solo cambia la fase de ajuste. T5 reduce a la mitad ambas tasas tras tres épocas sin mejora suficiente de la pérdida de validación, con mínimo 0,000001. T_smooth suaviza las etiquetas al 5 % durante el ajuste para reducir errores de alta confianza. La validación conserva la entropía cruzada habitual.
- Hybrid combina la ResNet18 congelada y la rama CNN sin aumento. Se compara de forma exploratoria con el extractor T1 de la ronda anterior. No permite atribuir las diferencias a un único factor.

Desde la raíz, con el entorno GPU activo, ejecutar `python train.py --data-dir outputs/datos-v2 --output-dir outputs/ronda2 --models e_aug e_aug_wd e_aug_bn e_crop e_erase t3b t4 t5 t_smooth hybrid --seeds 1337 1338 1339`. Los controles breves se guardan aparte en `smoke/`. Los historiales, curvas y pesos quedan bajo `outputs/ronda2/`. El análisis utiliza únicamente validación.

**Semilla 1337.** E_aug repite el historial de la primera ronda. E_crop empata al 85,48 %. El weight decay combinado cae al 76,71 %. T5 reduce por primera vez las tasas en la época 9 y alcanza 351/365 en la 15, dos aciertos más que T3b. Se mantienen todas las variantes para evitar seleccionar por una única inicialización.

**Semilla 1338.** E_aug_bn sube del 78,08 al 85,21 % entre semillas y E_crop llega al 84,93 %. T_smooth obtiene 352/365 frente a 348/365 de T3b. T4 y T5 empatan con 351 aciertos. La dispersión de BatchNorm aconseja revisar la media y la variabilidad antes de recomendarla.

**Semilla 1339.** E_crop baja al 78,08 %. E_erase mantiene el 83,29 % y supera en tres fotos a E_aug. T5 alcanza 352/365 en la época 13. El híbrido cierra la serie con 336/365.

## 9. Balance de la segunda ronda · Validación

Se completaron 30 entrenamientos (24 variantes y seis controles) con 8.836,62 segundos acumulados en las fases de entrenamiento y validación. Se verificaron los hashes de los 30 pesos finales y se reprodujo la exactitud registrada al volver a inferir sobre las 365 fotos de validación. Los seis controles reproducen los historiales originales y las fases de extractor de T4, T5 y T_smooth coinciden por semilla con T3b. [Resultados y curvas](informe/ronda2/README.md) · [Métricas, tiempos y pérdidas](informe/ronda2/metricas.csv) · [Créditos de las fotos](informe/v2/flowers_LICENSE.txt).

| Configuración | Validación (%) | F1 macro (%) | Decisión provisional |
|---|---:|---:|---|
| E_aug | 83,65 ± 1,61 | 83,46 | Mantener como mejor CNN por media. |
| E_aug_wd | 74,61 ± 3,40 | 74,46 | Descartar esta intensidad. Pierde en las tres semillas. |
| E_aug_bn | 81,92 ± 3,59 | 81,35 | La mejora con 1338 no se repite en las demás. |
| E_crop | 82,83 ± 4,12 | 82,52 | Mayor dispersión y menor media. |
| E_erase | 83,47 ± 0,32 | 83,27 | Alternativa estable. Suma dos aciertos menos que E_aug en las tres repeticiones. |
| T3b | 95,34 ± 0,27 | 95,26 | Referencia reproducida. |
| T4 | 95,98 ± 0,16 | 95,94 | Menor pérdida al final del ajuste que T3b (0,256 frente a 0,337). |
| T5 | 96,26 ± 0,16 | 96,21 | Mejor media. Suma 2, 3 y 5 aciertos frente a T3b. |
| T_smooth | 95,98 ± 0,42 | 95,92 | Menor pérdida media en la época elegida (0,187). |
| Hybrid | 92,33 ± 0,47 | 92,41 | No supera al extractor T1 de la primera ronda (92,51 %). |

**Interpretación.** Las primeras reducciones de tasa en T5 se aplicaron en las épocas 9, 6 y 6. Sus mejores épocas fueron 15, 15 y 13. Superó el objetivo del 96 % en las tres semillas. Ninguna CNN propia superó el 85 % de media. El borrado redujo la dispersión y elevó el recall de tulipanes del 72,92 al 76,25 %, pero no mejoró la media global.

**Confianza.** T_smooth cometió 2 errores entre 756 predicciones con confianza de al menos el 90 %, frente a 22 de 1.030 en T5 y 24 de 1.007 en T3b. También emitió menos predicciones por encima del umbral. Esta observación por sí sola no acredita una calibración mejor. La pérdida de entrenamiento suavizada no es directamente comparable con la convencional.

**Decisión.** T5 queda como candidato por el criterio previo. Solo aventaja a T4 y T_smooth en tres aciertos agregados sobre las mismas 365 fotos repetidas. La validación se ha utilizado para comparar muchas variantes. No se ha cerrado la selección ni se ha evaluado el test. No se modifican los pesos ni se escoge la mejor semilla a posteriori.

## 10. Tercera ronda · Plan previo

La segunda ronda queda archivada en el commit 338f6c8 con [pesos por semilla](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/ronda2-30). Se toma T5 como referencia fija (96,26 %). Dos comparaciones emparejadas, tres semillas cada una, sin cambiar el reparto v2, la regla de selección, las tasas iniciales, la paciencia, el lote ni los límites de épocas. No se cierra la selección ni se abre el test.

- T6 elimina el aumento aleatorio tanto en el extractor como en el ajuste de T5. Permite aislar el efecto del aumento en la mejor receta de la segunda ronda. Se esperan historiales de extractor iguales a los de T2.
- T7 conserva el aumento y combina el planificador de T5 con suavizado de etiquetas de 0,05 solo al ajustar layer4 y la cabeza. Se comprobará si disminuyen los errores de confianza alta sin perder exactitud. La validación sigue usando entropía cruzada sin suavizar.

Se compararán exactitud media, desviación, F1 macro, pérdida, errores con confianza ≥ 90 % y cobertura de ese umbral. Comando con el entorno GPU activo: `python train.py --data-dir outputs/datos-v2 --output-dir outputs/ronda3 --models t6 t7 --seeds 1337 1338 1339`.

**Seguimiento.** Con 1337, T6 acertó 345/365 (época 4) y T7 acertó 349/365 (época 8), frente a 351 de T5. Con 1338, T6 llegó a 348/365 (época 6). Mantenemos el plan sin cambios hasta disponer de las tres semillas.

## 11. Balance de la tercera ronda · Solo validación

Se completaron los seis entrenamientos en 1.865,48 segundos acumulados de entrenamiento y validación (31 min 5 s). Se comprobaron los hashes de los pesos y se reprodujo la exactitud de cada máximo al recargarlos. Los extractores coincidieron época a época con T2 (T6) y T5 (T7). Los tres ZIP de la segunda ronda quedaron publicados y se comprobaron sus SHA-256 en GitHub.

| Modelo | Aciertos 1337 / 1338 / 1339 | Validación (%) | F1 macro (%) | Pérdida media |
|---|---|---:|---:|---:|
| T5 · referencia de ronda 2 | 351 / 351 / 352 | 96,26 ± 0,16 | 96,21 | 0,213 |
| T6 · sin aumento | 345 / 348 / 346 | 94,89 ± 0,42 | 94,84 | 0,228 |
| T7 · con suavizado | 349 / 352 / 350 | 95,98 ± 0,42 | 95,92 | 0,187 |

**Aumento de datos.** Frente a T6, T5 gana 6, 3 y 6 aciertos, o 1,37 puntos de media. Las 1.095 predicciones por modelo repiten las mismas 365 imágenes. La mejora se observa en las tres semillas para esta configuración y reparto. Se conserva el aumento.

**Suavizado y planificador.** T7 redujo las tasas por primera vez en las épocas 12, 18 y 11. Sus máximos de exactitud llegaron antes, en 8, 12 y 7. Los tres archivos de predicciones son idénticos a los de T_smooth de la segunda ronda. El planificador no influyó en los pesos elegidos de T7. T7 tiene menor pérdida y 2 errores entre 756 predicciones con confianza ≥ 90 %, frente a 22 de 1.030 en T5. La cobertura también disminuyó. T6 registró 32 de 1.019.

**Decisión provisional.** Mantener T5 por la regla de exactitud media. Su ventaja sobre T7 es de tres aciertos acumulados. Tras 63 entrenamientos completos y 19 configuraciones, conviene parar la exploración sobre esta validación. La selección sigue abierta y el test v2 sigue reservado. [Curvas y métricas](informe/ronda3/README.md) · [Detalle por semilla](informe/ronda3/metricas.csv). Regenerar con `python resumen_ronda3.py` desde la raíz con los artefactos locales.

## 12. Cierre antes del test

Verificamos la huella de los 63 pesos finales y la correspondencia entre historiales, máximos e informes de validación. Comparamos las 19 configuraciones sin duplicar los controles y respetamos las versiones del código de cada ronda. Se corrigió la escritura de columnas opcionales de tasas en el resumen por semilla, sin alterar los pesos ni las métricas.

La [decisión global](informe/cierre/seleccion_global.json) fija T5 de la segunda ronda. Se conserva la semilla 1337 prefijada y la época de ajuste 15, con 351 aciertos de 365 en validación. La media del 96,26 % incluye también las otras dos semillas. Se descarta elegir la semilla 1339 por sus 352 aciertos, ya que supondría cambiar el criterio después de ver las cifras.

La [memoria](memoria-latex/main.pdf) y el [cuaderno](Defensa.ipynb) se han preparado con información de validación. La prueba interna sigue pendiente. Se ha añadido una comprobación de la huella elegida para impedir que el ganador de otra ronda consuma por error la prueba del reparto v2.

## 13. Revisión docente y alcance de los datos

**Pregunta.** ¿Qué podemos defender sobre la independencia de la reserva? La [auditoría](AUDITORIA_DOCENTE.md) verificó las 63 ejecuciones y 22.995 predicciones de validación. Al comparar únicamente nombres de clase y archivo del manifiesto con los directorios históricos, encontramos 285 coincidencias en entrenamiento y 39 en validación de fsi-trabajo2, y 244 y 38 en wt_transfer_gpu. La unión contiene 355 de las 365 rutas reservadas (97,26 %).

**Interpretación y decisión.** La presencia en una carpeta antigua no demuestra igualdad de contenido ni uso efectivo. En v2 no aparecen cruces de grupos o huellas registrados. Mantenemos el reparto cerrado porque excluir rutas ahora dejaría una muestra pequeña y seleccionada a posteriori. Limitamos la afirmación de independencia al ajuste y la selección de v2. Corregimos la descripción de SHA-256, calculado sobre los bytes del archivo. La semejanza visual se estudia aparte. No abrimos fotografías de prueba para esta comprobación.

## 14. Incertidumbre y parada de la búsqueda

**Motivo.** La desviación entre semillas describe variación de entrenamiento. Para estudiar la dependencia respecto a las fotos agrupamos las tres semillas por imagen y remuestreamos 365 imágenes emparejadas, 10.000 veces con semilla 1337. [Código reproducible](intervalos_validacion.py) sobre los CSV de validación.

| T5 frente a | Diferencia en puntos | Percentiles 2,5 y 97,5 | Corrige / pierde |
|---|---:|---:|---:|
| T6 | +1,37 | +0,27 a +2,56 | 22 / 7 |
| T3b | +0,91 | −0,18 a +2,10 | 21 / 11 |
| T4 | +0,27 | −0,55 a +1,19 | 17 / 14 |
| T7 | +0,27 | −0,91 a +1,55 | 17 / 14 |

**Decisión.** Conservamos el aumento y la selección de T5. La ventaja sobre T4 y T7 es de tres aciertos netos en tres pasadas. Los intervalos son descriptivos y posteriores a la selección. No justifican afirmar que T5 sea inequívocamente superior. Cerramos la búsqueda para limitar el ajuste a validación. Ningún cambio de pesos, semilla, arquitectura o datos.

## 15. Ensayo de validación y coste de inferencia

**Problema y acción.** El predictor por defecto heredaba T3b de la primera ronda. Centralizamos la resolución y verificación SHA-256 del cierre global en exp_comun.py para consola, evaluación y Flora. Se mantienen las opciones explícitas de diagnóstico. Retiramos las instrucciones de prueba con ganadores históricos.

**Comprobación.** Ejecutamos `python ensayo_validacion.py --medir`. Se verificaron permisos, espacio y ausencia del marcador. Se generaron CSV, informe por clase, matriz y ejemplos en outputs/ensayo-validacion. T5, semilla 1337 y época 15, reprodujo las 365 etiquetas predichas, 351 aciertos (96,16 %) y F1 macro 96,07 %. Los informes originales se conservaron.

**Medición.** Una pasada de calentamiento y cinco cronometradas en cada dispositivo, lotes de 32, PyTorch 2.6.0, entradas precargadas y sincronización CUDA. Mediana de 4,197 s en CPU AMD con cuatro hilos y 0,100 s en RTX 4070. Aceleración de 41,9 veces con las mismas 365 etiquetas. La comparación solo cubre inferencia por lotes. [Tiempos sin redondear](informe/cierre/inferencia.json).

## 16. Memoria y preparación de la defensa

Contrastamos Base con la función crear_modelo del [cuaderno docente](https://github.com/cayetanoguerra/cayetanoguerra.github.io/blob/master/ia/nbpy/redneuronal7.ipynb). Añadimos las diferencias de arquitectura y optimización, los límites de la comparación con ImageNet, los tiempos y la incertidumbre a la memoria. El ZIP de 20 fuentes recompila en limpio y reproduce el texto de las 19 páginas. La [guía de defensa](GUIA_DEFENSA.md) recoge ejemplos, límites de softmax y preguntas.

Pasaron 12 pruebas automáticas, incluidas las de integridad del cierre. La prueba de integración usa datos sintéticos aislados. Ejecutamos las ocho celdas de código del cuaderno con IPython. El paquete Mac revisado se extrajo en una carpeta temporal de Windows. Comprobamos permisos registrados, finales de línea, tres pruebas de Flora y predicción por consola sin selección local.

**Pendiente.** Confirmar el arranque en macOS, ensayar fotos externas propias y acordar responsable y equipo tras confirmar el historial de las demás copias. El marcador es local. La prueba definitiva sigue reservada.

## 17. Apertura de la prueba interna v2 · 23 de diciembre de 2026

Tras la confirmación de funcionamiento de Flora en Mac y la autorización del equipo en esta sesión, ejecutamos el protocolo en el PC Windows con RTX 4070. Referencia 030f8ad. Verificamos el manifiesto y la huella de T5, ronda 2, semilla 1337, época 15. No había marcador ni resultados previos en esta copia. El bloqueo es local. Fijamos como comparación los 351/365 de validación de ese mismo archivo. La orden de evaluación fue `python evaluate.py --final-test` en venv_gpu. Conservaremos el resultado sin reajustar el modelo.

**Incidencia.** Al preparar esta anotación, el intérprete de comandos interpretó las comillas invertidas como una orden y lanzó Python del sistema. Se detuvo al importar torch, antes de acceder al reparto o crear el marcador. Solo el proceso del entorno GPU realizó la inferencia. Conservamos test_usado.json, cuya huella coincide con la del cierre y el informe. No se repitió la evaluación.

## 18. Resultado definitivo y comparación

| Métrica | Validación de T5 1337 | Prueba interna v2 | Cambio en puntos |
|---|---:|---:|---:|
| Aciertos | 351/365 | 338/365 | — |
| Exactitud | 96,16 % | 92,60 % | −3,56 |
| Precisión macro | 96,14 % | 92,90 % | −3,24 |
| Sensibilidad macro | 96,06 % | 92,35 % | −3,70 |
| F1 macro | 96,07 % | 92,50 % | −3,57 |

El F1 ponderado fue 92,63 %. El intervalo orientativo de Wilson del 95 % para la exactitud es 89,45–94,87 % bajo independencia. La distancia con validación puede reflejar tanto la composición de las fotos como la selección repetida sobre validación. No identifica por sí sola la causa. Mantenemos la limitación histórica de la entrada 13. Ningún otro modelo se evaluó sobre esta partición.

**Control.** Copiamos sin cambios las cuatro salidas originales a [informe/final](informe/final/README.md). Con [analisis_final.py](analisis_final.py) cotejamos rutas, etiquetas, semilla, huellas y métricas de los dos CSV sin volver a cargar el modelo. El detalle por clase, la matriz y la [lista ordenada de fallos](informe/final/errores.csv) quedan disponibles para la defensa.

## 19. Interpretación y decisiones posteriores

**Confusiones.** Revisamos visualmente los 27 errores. Las rosas pasan de cuatro a nueve fallos y los dientes de león de uno a cinco. Siete rosas se clasificaron como tulipanes y solo un tulipán como rosa. T5 acertó 55 de las 56 predicciones de rosa, pero recuperó solo 55 de las 64 rosas reales. La etiqueta de tulipán recibió 12 falsos positivos. En la primera revisión planteamos una duda sobre la etiqueta de la fotografía 14381787252. Retiramos esa hipótesis en la entrada 20. Conservamos la etiqueta original y la puntuación completa para evitar una corrección retrospectiva favorable.

**Confianza.** La puntuación máxima media fue 97,99 %. Por debajo del 90 % encontramos 13 errores y 10 aciertos. De los otros 342 casos, 14 fueron errores, seis con al menos un 99 % de confianza. Mantuvimos el funcionamiento de Flora sin ajustar umbrales sobre la prueba.

**Cierre.** Actualizamos portada, resumen, capítulos 15–17, créditos, cuaderno y guía de defensa. La memoria incorpora la comparación de los mismos pesos, la matriz y tres casos de alta confianza. Se cierra la evaluación interna con 338 aciertos. Cualquier ajuste posterior requerirá otra evaluación independiente.

## 20. Revisión de la interpretación y de la memoria

**Caso 14381787252.** El equipo reconoce la flor como rosa, de acuerdo con su etiqueta. La clasificamos como error rosa → tulipán. La puntuación del 100 % ilustra exceso de confianza. La forma de los pétalos es una hipótesis visual, insuficiente para cuestionar la etiqueta. Revisamos la figura 6 y el informe sin cambiar etiquetas, pesos, predicciones ni recuentos.

**Diferencia entre particiones.** A las frecuencias de clase de prueba aplicamos las sensibilidades de validación. Obtuvimos 351,02 aciertos esperados (96,17 %). Cambiar las proporciones de clase apenas modifica la expectativa original de 351/365. La época elegida registró 99,97 % durante el entrenamiento con aumento y 96,16 % en validación. En la época 25 eran 100 % y 95,62 %. No cabe atribuir toda la diferencia a una causa única.

**Incertidumbre.** Añadimos a analisis_final.py un bootstrap independiente de los aciertos binarios de prueba y validación. NumPy, semilla 1337, 100.000 réplicas con 365 observaciones por partición. Los percentiles 2,5 y 97,5 de prueba menos validación son −6,85 y −0,27 puntos. El intervalo mantiene fijo el modelo y omite la selección sobre validación. El intervalo de Wilson ya incluido responde a otra pregunta, la incertidumbre de la exactitud en prueba.

**Trabajo futuro.** Priorizamos escenas externas independientes, comparación por grupos entre T5 y un conjunto de tres redes y calibración con datos de desarrollo. Son propuestas. Se mantiene la única evaluación de prueba y se trabaja exclusivamente con sus registros.

## 21. Auditoría docente de la versión final

**Objetivo.** Revisamos la [memoria](memoria-latex/main.pdf) frente a la captura del profesor y la práctica de instrumentos. La [auditoría final](AUDITORIA_FINAL.md) distingue los requisitos de las mejoras opcionales. Se ajustaron índice, resumen y referencias. El ZIP de 23 archivos se recompiló desde una carpeta limpia y reprodujo el texto de las 23 páginas.

**Verificación.** Las 21 filas del anexo coinciden con los resultados de 63 ejecuciones y 87 fases. Contrastamos 22.995 predicciones de validación y las 365 predicciones finales almacenadas. En una carpeta sin fotos ni pesos se reprodujeron los intervalos y la lista de 27 errores. Pasaron 12 pruebas automáticas y las ocho celdas del cuaderno. La integración usa datos sintéticos. No se repitió la prueba de flores.

**Correcciones y decisión.** La demo local y las guías de Windows y Mac aún describían la prueba como pendiente. Actualizamos su estado y dirigimos al análisis de los CSV. Se mantienen los resultados y el modelo T5. La publicación del paquete revisado, la comprobación de accesos del destinatario y el ensayo oral quedan para la entrega. El paquete Mac publicado anteriormente conserva el texto previo a la prueba.

## 22. Preparación de la entrega

El enunciado pide código anotado y memoria PDF. Reunimos ambos en un archivo con dos carpetas hermanas. FSI-Proyecto incluye el clasificador anotado, la memoria, el cuaderno, los pesos T5, los registros de las tres rondas y los resultados de prueba. FSI-Dataset conserva 2.922 imágenes de entrenamiento, 365 de validación y 365 de prueba, junto con 16 duplicados y dos conflictos en directorios separados. El marcador de la copia entregada usa una ruta relativa. El original permanece intacto.

La entrega se prepara para su distribución por enlace y puede revisarse sin acceso al repositorio. El script clasificador.py admite una foto propia o la verificación de integridad del dataset. La comprobación de archivos no repite la evaluación. Mantenemos las licencias y las atribuciones originales.

**Verificación de entrega.** Desde una extracción temporal en Windows comprobamos el manifiesto, las 3.670 imágenes, la carga de T5 y el ejemplo de margarita. Se ejecutaron las ocho celdas del cuaderno, las siete pruebas de cierre, demo y selección y los dos análisis desde CSV. Se reprodujo el listado de 27 errores sin nueva inferencia sobre prueba. El código se comparte en GitHub y el ZIP completo se reserva para distribución por OneDrive. La API de GitHub confirmó visibilidad pública en el momento de la revisión.
