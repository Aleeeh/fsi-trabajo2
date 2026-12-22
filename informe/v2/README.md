# Flores · Qué aprendimos antes del test

**T3b encabeza la validación con 95,34 ± 0,27 %**. T2 queda a 0,18 puntos. El resultado más claro para la CNN propia es el efecto del aumento de datos, que mejora las tres semillas. El test v2 sigue reservado y la selección está abierta.

[27 curvas de exactitud y pérdida](curvas.md) · [Diagnóstico por ejecución](diagnostico.csv) · [Comparaciones emparejadas](comparaciones.csv) · [Fallos por foto](fallos_por_foto.csv) · [Descargar pesos](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/entrenamiento-v2-27)

## Qué se ha medido

Usamos [el mismo reparto interno v2](../../auditoria/dataset.json) de 2.922 fotos para entrenar y 365 para validar. Las otras 365 están reservadas. Cada fila resume tres inicializaciones (1337, 1338, 1339) sobre las mismas fotos. La desviación muestral mide variación entre semillas. No mide la incertidumbre ante escenas nuevas. El histórico utilizó parte de estas imágenes y otros repartos, de modo que incluso el test interno tendrá esa limitación.

Se conserva el primer máximo de exactitud de validación por fase, con paciencia 10. Volvimos a inferir sobre validación desde los 27 pesos y comprobamos que los aciertos coinciden con los máximos registrados. F1 macro pondera por igual las cinco clases. El tiempo medio en segundos incluye el extractor en los ajustes parciales, en la RTX 4070.

| Modelo | Entrenamiento %¹ | Validación % | F1 macro % | Pérdida val.¹ | Segundos |
|---|---:|---:|---:|---:|---:|
| Base | 73,94 | 76,16 ± 1,26 | 75,82 | 0,726 | 154 |
| E_do02 · cuatro bloques | 88,75 | 80,27 ± 2,96 | 79,82 | 0,615 | 140 |
| WD4 · 0,0001 | 83,07 | 79,54 ± 4,45 | 79,22 | 0,608 | 157 |
| WD3 · 0,001 | 80,90 | 80,00 ± 0,27 | 79,55 | 0,584 | 222 |
| **E_aug · cuatro bloques con aumento** | 84,36 | **83,65 ± 1,61** | **83,46** | 0,494 | 212 |
| T1 · extractor | 93,05 | 92,51 ± 0,79 | 92,46 | 0,287 | 123 |
| T2 · ajuste de layer4 | 99,86 | 95,16 ± 0,32 | 95,11 | 0,234 | 227 |
| T3 · extractor con aumento | 91,20 | 92,97 ± 0,42 | 92,89 | 0,274 | 197 |
| **T3b · ajuste de layer4 con aumento** | 98,78 | **95,34 ± 0,27** | **95,26** | 0,227 | 366 |

¹ Valores en la época seleccionada. El entrenamiento se mide durante las actualizaciones, con dropout o aumento si procede. La validación se mide después, en modo evaluación. Una exactitud de entrenamiento menor puede ser normal. Las CNN usan 150 × 150 y las ResNet18 224 × 224 con normalización ImageNet. La comparación entre familias incluye también esas diferencias y el preentrenamiento.

## Cómo leer las curvas

![Pérdidas de entrenamiento y validación por semilla](perdidas.png)

Cada panel tiene escala propia. Las líneas punteadas muestran la pérdida de entrenamiento y las continuas, validación. Los puntos marcan los pesos guardados. Las seis fases de extractor previas al ajuste reproducen exactamente los historiales de T1 y T3 con la misma semilla. Se pueden consultar, por ejemplo, [el extractor](t3b_s1337/extractor/curvas.png) y [su ajuste](t3b_s1337/curvas.png).

- **Base y E_do02.** La base sigue reduciendo ambas pérdidas de forma parecida. Con cuatro bloques la pérdida de entrenamiento sigue bajando cuando la de validación ya repunta. La pérdida media de validación pasa de un mínimo de 0,579 a 0,843 al terminar. Hay sobreajuste tardío. Los 4,11 puntos ganados frente a la base combinan cambios de profundidad, anchura y dropout. No podemos asignarlos a uno solo.
- **Regularización.** WD4 cae al 74,52 % con la semilla 1339. WD3 reduce mucho la dispersión pero falla las mismas 46 fotos en las tres semillas. La estabilidad por sí sola puede ocultar errores sistemáticos. E_aug deja 34 fallos persistentes y gana 1,92, 3,56 y 4,66 puntos frente a E_do02, respectivamente. Sus máximos llegan en las épocas 50, 37 y 47. Recortar todas las CNN a 30 épocas perjudicaría esta comparación.
- **Extractores.** T1 y T3 se estabilizan pronto. El aumento aporta 0,46 puntos de media. Al descongelar layer4 se ganan 2,65 puntos sin aumento y 2,37 con aumento. T2 tarda un 38 % menos que T3b para entrenar. Ambos usan la misma arquitectura en inferencia.
- **Ajuste parcial.** En T2 la pérdida de entrenamiento se acerca a cero mientras la de validación crece. T3b oscila más, con un pico superior a 0,6 en la semilla 1338. Sus mínimos de pérdida llegan en las épocas 5, 2 y 6 y los máximos de exactitud en 14, 13 y 8. La pérdida media pasa de 0,199 en el mínimo a 0,227 en el punto elegido y 0,337 al final. No usaríamos los últimos pesos ni ampliaríamos las épocas.

La entropía cruzada penaliza mucho un error seguro aunque la cantidad de aciertos apenas cambie. En T3b hay 24 errores con confianza ≥ 90 % entre 51 fallos, frente a 33 de 53 en T2. La confianza media de T3b es 97,12 % para un 95,34 % de aciertos. Es una señal de posible exceso de confianza, insuficiente para caracterizar por completo la calibración.

## ¿Cuánto cambia la decisión al cambiar de foto?

| T3b frente a T2 | Corrige | Introduce | Ambos fallan |
|---|---:|---:|---:|
| 1337 | 6 | 5 | 11 |
| 1338 | 7 | 7 | 10 |
| 1339 | 9 | 8 | 10 |

La ventaja neta es de dos aciertos en 1.095 predicciones repetidas sobre 365 fotos. Para estimar sensibilidad a la composición de validación remuestreamos 10.000 veces las 365 fotos con reemplazo, manteniendo juntas las tres semillas y ambos modelos. Los percentiles 2,5 y 97,5 de la diferencia T3b − T2 van de **−1,19 a +1,64 puntos**. En E_aug − E_do02 van de **+1,37 a +5,39**. Es una comprobación exploratoria condicionada a estos pesos. No corrige la selección previa por validación ni reproduce entrenamientos en otros repartos.

## En qué se equivoca cada modelo

Porcentaje medio de imágenes de cada clase correctamente reconocidas (recall).

| Clase | Fotos | E_aug | T2 | T3b |
|---|---:|---:|---:|---:|
| Margaritas | 63 | 88,36 | 95,77 | 94,18 |
| Dientes de león | 90 | 89,26 | 96,30 | 98,89 |
| Rosas | 63 | 77,25 | 96,30 | 94,18 |
| Girasoles | 69 | 90,34 | 98,07 | 99,03 |
| Tulipanes | 80 | 72,92 | 90,00 | 90,00 |

E_aug confunde 31 veces tulipanes con rosas y 15 en sentido inverso. En T3b bajan a 7 y 5, pero aparecen 9 tulipanes clasificados como girasoles. Son conteos agregados sobre las tres semillas. [Matriz de E_aug](e_aug_s1337/evaluacion_val/matriz.png) · [T2](t2_s1337/evaluacion_val/matriz.png) · [T3b](t3b_s1337/evaluacion_val/matriz.png).

![Diez errores de T3b en las tres semillas](persistentes.jpg)

Arriba de cada pie figura la etiqueta del dataset. Debajo aparecen las predicciones abreviadas y sus confianzas en orden de semilla. Las rutas se identifican filtrando la columna t3b por 3 en [fallos por foto](fallos_por_foto.csv), en el orden mostrado. Siete de las diez fallan también siempre en T2.

En 3, 4 y 7 la flor ocupa muy poco espacio. En 6 hay desenfoque. En 1, 2, 5 y 9 la vista parcial dificulta reconocer la silueta. En 8 y 10 conviene comprobar la etiqueta original por la escena y la forma de las flores. Son hipótesis visuales. No hemos cambiado ni excluido ninguna imagen. Revisar la fuente sin usar el acierto del modelo como criterio de etiquetado.

## Decisión antes de abrir el test

1. **Prioridad alta.** Si queda tiempo para un experimento, repetir T3b cambiando solo la tasa de layer4 de 0,0001 a 0,00003. Mantener la cabeza en 0,001, las tres semillas, aumento, paciencia y reparto. La hipótesis es reducir las oscilaciones del ajuste. Hacerlo en una serie aparte, registrar la tasa y comparar con T3b bajo la misma receta. El script actual fija la tasa en transfer.py. Cambiarla altera la huella y requiere planificar la comparación antes de cerrar. No se ha ejecutado esta variante.
2. **Para mejorar la CNN propia**, probar E_aug con weight decay 0,001. WD3 y E_aug se probaron por separado. Su combinación podría estabilizar el aprendizaje o regularizar demasiado. Comparar exclusivamente contra E_aug.
3. **Mantener el criterio acordado.** En los historiales de ajuste de T3b, elegir el mínimo de pérdida daría 94,16 % frente al 95,34 % actual. Es una lectura retrospectiva con el mismo extractor y la parada existente. Cambiar el monitor desde la primera fase exigiría repetir el entrenamiento. No elegir una regla diferente por semilla.
4. Si se cierra con estas nueve configuraciones, la regla de [selección](../../ROADMAP.md) favorece T3b y usa la semilla prefijada 1337. Ese archivo obtuvo 349/365 en validación. Evitar seguir añadiendo variantes por diferencias de una o dos fotos. Acordar un único equipo para la evaluación final y distinguir su resultado de las medias anteriores.

## Acceso y reproducción

Desde la rama `mejora/cnn-reproducible` se pueden leer todos los resultados sin GPU. Cada carpeta contiene las curvas, el historial y los metadatos. En `evaluacion_val/` están la matriz, los ejemplos, las predicciones y el informe por clase. Para regenerar los resúmenes ejecutad `python informe/v2/analizar.py` desde la raíz con las dependencias del proyecto.

Los [tres ZIP](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/entrenamiento-v2-27) contienen nueve pesos finales de fase y dos extractores intermedios por semilla. Verificad [SHA256SUMS](SHA256SUMS) y extraed en una copia limpia de la raíz. Se crea `outputs/entrenamiento-v2/`. Para reunir los artefactos, copiad también las carpetas `*_s13*` de este informe dentro de ese directorio conservando los pesos. Para inferencia basta un ZIP y el código. Los datos se reconstruyen con [la guía de Windows](../../ROADMAP.md) o [la de Mac](../../ROADMAP_MAC.md). No ejecutéis el test al comprobar los archivos.

[Créditos de las fotos](flowers_LICENSE.txt) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Las figuras incluyen miniaturas, composiciones y ejemplos transformados del conjunto TensorFlow Flowers.
