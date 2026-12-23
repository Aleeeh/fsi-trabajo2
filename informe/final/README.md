# Prueba interna v2 · 23 de diciembre de 2026

**Resultado definitivo de T5 · 338/365 (92,60 %) y F1 macro 92,50 %.** La evaluación ya se realizó. Para revisar el análisis basta ejecutar `python analisis_final.py` desde la raíz. Lee los CSV y los informes guardados, verifica la correspondencia con el manifiesto y el cierre, y reconstruye la lista de fallos. No ejecuta la red.

- [Informe original](report.json) · [Predicciones](predicciones.csv) · [27 fallos ordenados por confianza](errores.csv)
- [Matriz de confusión](matriz.png) · [Ejemplos](ejemplos.png) · [Selección previa](../cierre/seleccion_global.json)
- [Validación de los mismos pesos](../ronda2/t5_s1337/evaluacion_val/report.json) · [Memoria, capítulos 15–17](../../memoria-latex/main.pdf)

## Qué cambió desde validación

El archivo de la semilla 1337 obtuvo 351/365 en validación. La prueba registra 13 aciertos menos y una diferencia de −3,56 puntos. El F1 macro baja 3,57 puntos, del 96,07 % al 92,50 %. Las dos particiones contienen fotografías diferentes. No se pueden emparejar los fallos imagen a imagen. La media del 96,26 % de las tres semillas corresponde a la selección de la receta.

| Clase | Aciertos | Precisión | Sensibilidad | F1 | Fallos en validación → prueba |
|---|---:|---:|---:|---:|---:|
| Margarita | 58/63 | 90,63 % | 92,06 % | 91,34 % | 3 → 5 |
| Diente de león | 84/89 | 96,55 % | 94,38 % | 95,45 % | 1 → 5 |
| Rosa | 55/64 | 98,21 % | 85,94 % | 91,67 % | 4 → 9 |
| Girasol | 67/70 | 93,06 % | 95,71 % | 94,37 % | 0 → 3 |
| Tulipán | 74/79 | 86,05 % | 93,67 % | 89,70 % | 6 → 5 |

De los 27 errores, 17 involucran tulipanes, cinco como etiqueta real y doce como predicción incorrecta. Siete de esos doce proceden de rosas, cuatro de margaritas y uno de girasol. En sentido inverso solo un tulipán se clasificó como rosa. Las rosas y los dientes de león suman nueve de los trece fallos adicionales respecto a validación.

## Confianza y revisión de imágenes

| Puntuación mínima | Fotos incluidas | Fallos incluidos | Fallos que quedan por debajo |
|---|---:|---:|---:|
| 80 % | 350 | 20 | 7 |
| 90 % | 342 | 14 | 13 |
| 95 % | 335 | 11 | 16 |
| 99 % | 312 | 6 | 21 |

Los grupos son acumulativos. En validación fallaban 9 de 347 predicciones con al menos el 90 % de confianza. En prueba fallan 14 de 342. Revisar las 23 fotos restantes permitiría inspeccionar 13 fallos, pero también 10 aciertos. La confianza media de 97,99 % supera la exactitud en 5,39 puntos. Este diagnóstico no establece un umbral de uso ni cambia el funcionamiento de Flora.

Revisamos visualmente los 27 errores. En la fotografía 14381787252 el modelo clasificó una rosa como tulipán con un 100 % de confianza. La forma de copa podría contribuir a la confusión. Ni la puntuación ni el parecido visual permiten deducir un error de etiquetado. Las hipótesis sobre la escala y el fondo requieren un protocolo nuevo.

## Comprobación de la diferencia

Al mantener la sensibilidad de validación y ponderar por la cantidad de fotos de prueba de cada clase, la exactitud estimada es 96,17 %. La composición de clases apenas explica la caída. En 100.000 remuestreos independientes de los indicadores de acierto de cada partición (NumPy, semilla 1337), el 95 % central de la diferencia prueba menos validación va de −6,85 a −0,27 puntos. Este análisis descriptivo mantiene T5 fijo y no corrige el efecto de elegirlo entre 19 configuraciones.

El intervalo de Wilson del 95 % es 89,45–94,87 % bajo el supuesto de observaciones independientes. Las 355 coincidencias de ruta históricas impiden equiparar este reparto a una colección externa inédita. No se modificaron las etiquetas, los pesos ni la selección.

Las fotografías de ejemplos.png se identifican por nombre en el [registro de licencias](../v2/flowers_LICENSE.txt). Las cuatro superiores son los fallos con mayor confianza y las inferiores los aciertos con menor confianza, en orden de izquierda a derecha.


**Fila superior**

- [roses/14381787252_e8e12e277a_n.jpg CC-BY by Helgi Halldórsson](https://www.flickr.com/photos/8058853@N06/14381787252/)
- [daisy/14221848160_7f0a37c395.jpg CC-BY by DaveBleasdale](https://www.flickr.com/photos/sidelong/14221848160/)
- [daisy/2045022175_ad087f5f60_n.jpg CC-BY by Audrey](https://www.flickr.com/photos/audreyjm529/2045022175/)
- [tulips/3238068295_b2a7b17f48_n.jpg CC-BY by Franklin Heijnen](https://www.flickr.com/photos/franklinheijnen/3238068295/)


**Fila inferior**

- [daisy/476856232_7c35952f40_n.jpg CC-BY by sunshinecity](https://www.flickr.com/photos/sunshinecity/476856232/)
- [tulips/8614237582_74417799f4_m.jpg CC-BY by Orangeaurochs](https://www.flickr.com/photos/orangeaurochs/8614237582/)
- [roses/15901230359_1819e96b89_n.jpg CC-BY by Prayitno / Thank you for (9 millions +) views](https://www.flickr.com/photos/prayitnophotography/15901230359/)
- [dandelion/18001393975_2a6acaabd8.jpg CC-BY by けんたま/KENTAMA](https://www.flickr.com/photos/79786806@N07/18001393975/)
