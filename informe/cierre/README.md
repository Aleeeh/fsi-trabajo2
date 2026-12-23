# Selección global · T5

Tras comparar [19 configuraciones](../comparacion.csv), el modelo elegido es T5 de la segunda ronda, semilla 1337, época 15 de ajuste. La media de validación fue 96,26 ± 0,16 %. La ejecución prefijada obtuvo 351/365 (96,16 %). **El test sigue reservado.**

## Revisión sin GPU

Desde la raíz, `python -c "from comparar_rondas import comparar; print(comparar()[0])"` verifica los informes incluidos en Git. La comparación conserva la primera medición de los controles E_aug y T3b tras verificar la igualdad de sus historiales. Cada ronda conserva su propia receta. Se ordenan por mayor media de exactitud, menor desviación muestral y nombre. El archivo elegido corresponde a la primera semilla prefijada.

Los registros de [primera](entrenamiento-v2/selection.json), [segunda](ronda2/selection.json) y [tercera](ronda3/selection.json) ronda identifican los ganadores locales. La [decisión global](seleccion_global.json) determina cuál debe usarse. El script de cierre requiere todos los pesos locales y no hace falta ejecutarlo para consultar el resultado.

## Usar el modelo en una imagen propia

1. Descargar [pesos de la segunda ronda, semilla 1337](https://github.com/Aleeeh/fsi-trabajo2/releases/download/ronda2-30/pesos-ronda2-1337.zip). Verificar su [SHA-256](../ronda2/SHA256SUMS) y extraer en la raíz de una copia limpia del proyecto.
2. Copiar `informe/cierre/ronda2/selection.json` a `outputs/ronda2/selection.json`. Este registro permite comprobar automáticamente los pesos al predecir.
3. En el entorno del proyecto, ejecutar `python predict.py foto_propia.jpg --root outputs/ronda2`. No usar imágenes de la prueba reservada.

La entrada de prueba final del equipo queda pendiente. Solo se utilizará en un equipo y con los pesos registrados. El bloqueo de evaluación es local a la copia de datos.
