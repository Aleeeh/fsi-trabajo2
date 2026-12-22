# Diario experimental · Clasificación de flores

Reconstrucción a partir de la [memoria histórica](MEMORIA.md), la [auditoría](auditoria/dataset.json), el [protocolo](ROADMAP.md) y el [análisis de validación](informe/v2/README.md). Las entradas siguen el orden de las decisiones. Los resultados v2 corresponden al commit `e0cc301`. Seguimos sin cerrar la selección ni abrir el test v2.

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

## 7. Propuestas pendientes de ejecución

| Prioridad | Cambio frente a la referencia | Motivo |
|---|---|---|
| Alta · T4 | T3b con tasa de layer4 de 0,00003 | Comprobar si se reducen las oscilaciones y los errores de alta confianza. |
| Alta · E_aug_wd | E_aug con weight decay de 0,001 | Comprobar si la estabilidad de WD3 se conserva al combinarlo con el aumento. |
| Media · T5 | Añadir ReduceLROnPlateau | Estudiar si bajar la tasa ante un estancamiento ayuda al ajuste. |
| Media · E_aug_bn | Añadir BatchNorm a E_aug | Reevaluar su efecto bajo el nuevo protocolo y con aumento. |
| Opcional · Hybrid | Combinar la rama propia con ResNet18 | Comprobar si las características se complementan. Solo se verificó la ejecución breve. |

Antes de añadir una variante, registrar la hipótesis, el cambio aislado, la versión del código y el criterio de comparación. Conservar las tres semillas y separar las series incompatibles. Al terminar, anotar métricas, limitaciones, decisión y enlaces a los artefactos.

[Curvas por semilla](informe/v2/curvas.md) · [Diagnóstico por ejecución](informe/v2/diagnostico.csv) · [Pesos](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/entrenamiento-v2-27)
