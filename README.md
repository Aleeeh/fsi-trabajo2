# Clasificación de flores con CNN y ResNet18

[Instrucciones del paquete académico](LEEME-ENTREGA.txt). La entrega por OneDrive se prepara por separado. El código fuente automático de GitHub no incluye los pesos ni las imágenes originales.

[Flora · Demostración interactiva](DEMO.md). En Mac, [descarga Flora-Mac.zip con T5 incluido](https://github.com/Aleeeh/fsi-trabajo2/releases/download/entrega-final-v2/Flora-Mac.zip), descomprime el ZIP y abre **Abrir Flora.command**. En Windows con Python 3.13 de 64 bits, descarga [Flora-Windows.zip con T5 incluido](https://github.com/Aleeeh/fsi-trabajo2/releases/download/flora-windows/Flora-Windows.zip), descomprime el ZIP y abre **Abrir Flora.cmd**.

[Auditoría final](AUDITORIA_FINAL.md) · [Guía de defensa y ensayo](GUIA_DEFENSA.md) · [Diario experimental · decisiones, motivos y resultados](DIARIO_EXPERIMENTAL.md)

[Pesos de la segunda ronda](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/ronda2-30) · [SHA-256](informe/ronda2/SHA256SUMS). Cada ZIP contiene diez modelos y cuatro extractores de una semilla. Extraer en la raíz de una copia limpia del proyecto. Los pesos se guardan bajo `outputs/ronda2/`. Las imágenes del informe usan los [créditos de TensorFlow Flowers](informe/v2/flowers_LICENSE.txt).

**[Resultados v2 y análisis antes del test](informe/v2/README.md)** · [27 curvas](informe/v2/curvas.md) · [Pesos por semilla](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/entrenamiento-v2-27)

**[Prueba interna completada](informe/final/README.md) · 338/365 (92,60 %) y F1 macro 92,50 %.** T5, semilla 1337, época 15. El mismo archivo acertó 351/365 en validación. La prueba v2 ya se utilizó. Consultad los resultados guardados sin repetirla.

[Memoria PDF](memoria-latex/main.pdf) · [Proyecto para Overleaf](Memoria-FSI-LaTeX.zip) · [Cuaderno de defensa](Defensa.ipynb) · [19 configuraciones](informe/comparacion.csv)

[Segunda ronda](informe/ronda2/README.md) · [Tercera ronda](informe/ronda3/README.md) · [Pesos de la tercera ronda](https://github.com/Aleeeh/fsi-trabajo2/releases/tag/ronda3-6) · [SHA-256](informe/ronda3/SHA256SUMS)

Para revisar la entrega bastan la memoria y los informes. Con NumPy y scikit-learn instalados, ejecutad `python analisis_final.py` y `python intervalos_validacion.py` desde la raíz. Ambos leen resultados guardados. Las guías siguientes documentan el entrenamiento histórico.

- **[Mac con chip M · Terminal y MPS](ROADMAP_MAC.md)**. Desde un clon limpio hasta la evaluación, con instrucciones para trabajar desde dos portátiles.
- **[Windows con RTX 4070 · PowerShell y CUDA](ROADMAP.md)**. Entorno local y comandos por etapas.

La evaluación final se completó el 23 de diciembre de 2026. El bloqueo es local a cada copia. No repitáis la prueba desde otro equipo. Usad `python analisis_final.py` para revisar los resultados guardados.

- [Memoria](MEMORIA.md) recoge los experimentos históricos y sus limitaciones.
- [Auditoría](auditoria/) contiene el reparto v2, las parejas revisadas y el hash de referencia. Los originales y los pesos se mantienen fuera del historial de Git. El informe incluye copias de métricas y figuras.
- [Estado de la entrega](PENDIENTES.md) separa las tareas implementadas de las que requieren el entrenamiento completo.

## Elección de los datos

El [enunciado enlazado por el proyecto](https://github.com/cayetanoguerra/cayetanoguerra.github.io/blob/master/ia/nbpy/redneuronal7.ipynb#L896-L910) recomienda 4–7 clases, con al menos 20 fotos de entrenamiento y 5 de validación por clase. Pide curvas de exactitud, aumento de datos, comparación de hiperparámetros y una explicación de la entropía cruzada. Los cuadernos aportan además criterios de preparación, transferencia y una extensión híbrida. El enlace no acredita una aprobación docente específica de colecciones externas.

| Fuente | Aportación | Decisión |
| --- | --- | --- |
| [TensorFlow Flowers](https://www.tensorflow.org/datasets/catalog/tf_flowers) | 3.670 imágenes, cinco clases ya utilizadas. | Mantener para comparar las arquitecturas con las mismas etiquetas. |
| [Oxford Flowers 102](https://www.tensorflow.org/datasets/catalog/oxford_flowers102) | 8.189 fotos, 102 categorías, 10 imágenes por clase en entrenamiento y 10 en validación. | El reparto oficial queda por debajo del mínimo de entrenamiento. Cambiar las categorías o el reparto plantearía otro experimento. |
| [Flowers Recognition](https://www.kaggle.com/alxmamaev/flowers-recognition/data) | Su ficha declara 4.242 imágenes, cinco clases, procedencia mixta y licencia desconocida. | No mezclar. La etiqueta chamomile no equivale automáticamente a daisy y faltaría comprobar derechos y solapamientos. |
| Fotos propias nuevas | Escenas independientes de las mismas cinco clases. | Preferibles para prueba externa. Registrar autor, permiso, fecha o sesión y evitar ráfagas o fotos ya utilizadas. |

Las imágenes de [flower_photos.tgz](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) llevan atribuciones individuales [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) según el LICENSE.txt del archivo. La preparación conserva el listado como `flowers_LICENSE.txt`. Al reproducir fotos en la memoria, citar fotógrafo, enlace original, licencia y modificaciones. Las rutas de `predicciones.csv` permiten localizar los créditos.

## Qué se ha corregido

La versión histórica se conserva en [0cc9ad3](https://github.com/Aleeeh/fsi-trabajo2/tree/0cc9ad3). La nueva rama unifica los scripts de semillas y variantes en un solo bucle que no carga imágenes de prueba. Los antiguos nombres de scripts de experimentos son accesos al protocolo nuevo. Las opciones de línea de comandos y el formato de pesos han cambiado. Los entrenamientos escriben en `outputs/`. La carpeta `informe/` conserva los resultados publicados y los análisis derivados.

| Etiqueta | Entrenamiento | Validación | Prueba interna |
| --- | ---: | ---: | ---: |
| daisy | 505 | 63 | 63 |
| dandelion | 714 | 90 | 89 |
| roses | 510 | 63 | 64 |
| sunflowers | 557 | 69 | 70 |
| tulips | 636 | 80 | 79 |
| **Total** | **2.922** | **365** | **365** |

Se calcula SHA-256 sobre los bytes del archivo, se decodifican las fotos en RGB y se comparan miniaturas de luminancia de 32 × 32 mediante correlación normalizada (umbral 0,955). La revisión de [pairs.csv](auditoria/pairs.csv) encontró tres pares exactos y dieciséis candidatos visuales. Se descartaron dos coincidencias espurias de paisajes (`distinct`), identificadas por hash. Para los grupos conectados se conserva una sola copia o se excluye el grupo completo ante etiquetas contradictorias. El índice de [manifest.csv](auditoria/manifest.csv) explica cada inclusión y descarte. Este filtro puede pasar por alto recortes fuertes, espejados y cambios de perspectiva. Revisar de nuevo las parejas si cambia la fuente.

## Implementación

- `prepare_data.py` genera una carpeta nueva e identifica el reparto por el hash de su manifiesto. El entrenamiento comprueba los archivos de train y val. La lectura de test se reserva para el cierre.
- `modelo.py` define las CNN, la red híbrida y las transformaciones comunes a entrenamiento e inferencia. Las salidas son logits. Con la clase correcta c, CrossEntropyLoss equivale a −log(softmax(logits)[c]). Al pasar de 0,9 a 0,1 de probabilidad correcta, la pérdida sube de 0,105 a 2,303.
- `train.py` guarda los mejores pesos por fase, métricas y curvas de pérdida y exactitud. `transfer.py` mantiene BatchNorm congelada y aplica tasas diferentes a la cabeza y al último bloque.
- `select_model.py` calcula medias y desviaciones muestrales comparables, y registra la elección y el hash de los pesos. `evaluate.py` genera predicciones, matriz, informe por clase y ejemplos. `predict.py` clasifica una foto sin descargar pesos adicionales.
- `test_pipeline.py` prueba el flujo con fotos sintéticas en carpetas temporales. Las cifras de estas pruebas y de `--smoke` no son resultados científicos.
