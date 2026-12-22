# Pendientes

Estado a 19-12-2026: los experimentos están prácticamente cerrados (ver la sección
«Repetición en GPU, semillas y mejora de la CNN propia» de `MEMORIA.md`). Quedan:

- [ ] **1. Weight decay (prueba opcional).** Probar `weight_decay` en Adam sobre la mejor CNN
  (E_do02), la única regularización sin tocar. Si no mejora, refuerza el argumento de que
  la CNN propia ya no da más.
- [ ] **2. Código comentado.** El enunciado pide un script o notebook comentado: repasar los
  comentarios de los scripts (`train.py`, `transfer.py`, `modelo.py`, `semillas.py`,
  `cnn_mejoras.py`...) o reunirlo todo en un notebook.
- [ ] **3. Memoria final.** Incrustar curvas y matrices de confusión en `MEMORIA.md`, añadir una
  tabla resumen de todas las pruebas y exportarla a PDF.
- [ ] **4. Cerrar el PR 1.** Actualizar el PR 1, fusionarlo en `main` y que lo revise también
  el compañero.

Para reproducir en el portátil: el entorno necesita `torch`/`torchvision` (CUDA si hay GPU),
`matplotlib` y `scikit-learn`; los datos se regeneran con
`python prepare_data.py <carpeta flower_photos>` (2933 / 368 / 367, semilla 1337).
