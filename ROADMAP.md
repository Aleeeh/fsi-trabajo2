# Roadmap de entrenamiento local · FSI

> **Guía histórica.** El bloque 6 compara solo la primera ronda. No uséis su ganador para el test. La [selección global](informe/cierre/README.md) corresponde a T5 de la segunda ronda. El equipo mantiene reservada la prueba.

Esta guía utiliza PowerShell en Windows. Para Apple Silicon, sigue la **[guía de Mac con chip M](ROADMAP_MAC.md)**. Acordad qué equipo hará la única evaluación final antes de entrenar.

**Punto de partida en este PC.** El reparto v2 y el entorno de GPU ya están preparados. Abre PowerShell y ejecuta los bloques 1, 3 y 4. El bloque 2 solo se necesita para reconstruir los datos o incorporar una prueba externa. Lee el 5 antes de cerrar la selección. Reserva el bloque 7 para el final.

Los resultados previos son históricos. Un cambio de reparto obliga a reentrenar desde cero todas las CNN y a partir de los pesos de ImageNet para cada nueva ResNet. No reutilices los modelos entrenados en el reparto anterior.

## 1. Comprobar la carpeta y la GPU

```powershell
Set-Location -LiteralPath "$HOME\Documents\26-27\FSI\CNN - Trabajo 2\cnn-reproducible"
$py = '..\venv_gpu\Scripts\python.exe'
$datos = 'outputs\datos-v2'
$serie = 'outputs\entrenamiento-v2'
git branch --show-current
& $py -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
& $py -m pip check
Get-Content "$datos\dataset.json"
```

La rama debe ser `mejora/cnn-reproducible`. Se verificó Python 3.13.14, torch 2.6.0+cu124, torchvision 0.21.0+cu124 y RTX 4070 con 12 GB. El ejecutable se llama directamente, sin activar el entorno. Repite la definición de variables en cada terminal nueva.

<details>
<summary>Solo si se necesita crear otro entorno</summary>

En esta máquina el entorno existente funciona. Para aislar otro, desde la raíz de la rama:

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt
& $py -m pip check
```

La primera ResNet necesita acceso a los pesos de ImageNet si no están en la caché de Torch. En este equipo ya se verificó la caché.
</details>

## 2. Elegir el alcance de la prueba antes de entrenar

**Opción A · Reparto interno ya preparado.** Las 3.670 fotos originales están en `..\dl_flowers\flower_photos`. El reparto nuevo contiene 2.922/365/365. La huella que sigue debe coincidir con la de auditoria/dataset.json.

```powershell
(Get-FileHash "$datos\manifest.csv" -Algorithm SHA256).Hash
(Get-Content 'auditoria\dataset.json' -Raw | ConvertFrom-Json).manifest
```

Si se parte de una copia sin datos, extraer [el archivo original](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) y ejecutar una sola vez:

```powershell
& $py prepare_data.py '..\dl_flowers\flower_photos' --data-dir $datos --seed 1337
```

El preparador rechaza un destino existente. Conserva los originales. Las carpetas `data` de los otros dos directorios de trabajo y los ensayos preliminares en `outputs` no participan en esta serie.

**Opción B · Prueba independiente recomendada si se consiguen escenas nuevas.** Usa fotos propias o autorizadas nunca consultadas durante el desarrollo. Hay que aportar cinco carpetas hermanas llamadas daisy, dandelion, roses, sunflowers y tulips. Registrar atribuciones en LICENSE.txt y revisar manualmente las etiquetas y las fotos de la misma sesión. Una muestra pequeña por clase da estimaciones muy variables.

```powershell
$datos = 'outputs\datos-externos'
$serie = 'outputs\entrenamiento-externo'
& $py prepare_data.py '..\dl_flowers\flower_photos' --external-test '..\fotos_nuevas' --data-dir $datos
Get-Content "$datos\dataset.json"
Import-Csv "$datos\pairs.csv" | Format-Table
```

Aquí se usa el 90/10 interno y las nuevas fotos únicamente para test. Se excluyen escenas coincidentes entre ambas fuentes. Revisa las coincidencias antes de continuar. Mantén las variables de la opción elegida en el resto de la guía. Una nueva partición interna no convierte las fotos ya consultadas en evidencia externa.

## 3. Probar sin gastar la evaluación

```powershell
& $py -m unittest -v test_pipeline
& $py train.py --data-dir $datos --output-dir "$serie\verificacion" --models base e_do02 t2 t3b hybrid --seeds 1337 --smoke --workers 0
```

La primera orden usa datos sintéticos. La segunda utiliza 20 fotos de entrenamiento y 20 de validación, una época por fase, y se guarda en una subcarpeta smoke. No permite seleccionar esos modelos para la evaluación. Una exactitud baja en esta comprobación no es un motivo para descartar una arquitectura.

## 4. Reentrenamiento principal

**Hipótesis.** Más capacidad puede mejorar la CNN propia. La regularización puede reducir el sobreajuste. El ajuste parcial de ResNet18 debería aventajar a la CNN desde cero. El aumento se evalúa por separado en ambas familias.

Ejecuta cada bloque cuando termine el anterior. Se usan las semillas 1337, 1338 y 1339, Adam, lote 32, paciencia 10 y dos trabajadores. Cada ejecución empieza desde su propia inicialización. No ejecutes dos procesos sobre el mismo destino.

```powershell
& $py train.py --data-dir $datos --output-dir $serie --models base e_do02 --seeds 1337 1338 1339
```

`base` es la CNN de tres bloques con dropout 0,40. `e_do02` tiene cuatro bloques de 64/128/256/256 y dropout 0,20. Límite de 100 épocas. Examina las dos curvas de pérdida y exactitud.

```powershell
& $py train.py --data-dir $datos --output-dir $serie --models wd4 wd3 e_aug --seeds 1337 1338 1339
```

Cada prueba modifica solo E_do02. `wd4` y `wd3` usan weight decay de 0,0001 y 0,001. `e_aug` aplica volteo, giro, zoom y cambios de brillo y contraste solo en entrenamiento. Revisa la imagen aumento.png y comprueba que las etiquetas se mantienen.

```powershell
& $py train.py --data-dir $datos --output-dir $serie --models t1 t2 t3 t3b --seeds 1337 1338 1339
```

T1 y T3 entrenan el clasificador, sin y con aumento. T2 y T3b repiten internamente su fase de extractor y parten de su mejor época para ajustar layer4. El máximo es de 30 épocas por fase. El coste total incluye el extractor. Los comandos no dependen de checkpoints previos.

**Interrupciones.** Repite el mismo comando. Las ejecuciones completas con los mismos metadatos y pesos se omiten. Una ejecución incompleta vuelve a empezar por su primera fase. Si cambia la configuración o el código, utiliza una serie nueva. Si Windows tiene problemas de carga, usa `--workers 0` en toda la nueva serie. Si falla por memoria, aplica `--batch-size 16` de forma uniforme. No mezcles protocolos.

## 5. Diagnóstico y pruebas opcionales antes de cerrar

```powershell
& $py evaluate.py --data-dir $datos --checkpoint "$serie\e_do02_s1337\model.pth"
& $py evaluate.py --data-dir $datos --checkpoint "$serie\t2_s1337\model.pth"
Get-Content "$serie\e_do02_s1337\evaluacion_val\report.json"
```

Comparar solo en validación. Examina las rosas confundidas con tulipanes en la matriz y comprueba las fotos en ejemplos.png. Este archivo muestra hasta cuatro errores de alta confianza y cuatro aciertos de baja confianza. Una brecha menor con aumento no implica por sí sola mejor generalización.

**Extensión del tercer notebook.** Si se decide incluirla, ejecutar antes de la selección y añadir `hybrid` a la lista de candidatos del bloque 6. Su rama ResNet18 congelada aporta 512 características y la CNN entrenable 256. Comparten la misma vista de la imagen a dos resoluciones.

```powershell
& $py train.py --data-dir $datos --output-dir $serie --models hybrid --seeds 1337 1338 1339
```

**Estudio separado del criterio de parada.** Usar una carpeta distinta para medir qué ocurre al minimizar la pérdida de validación en lugar de maximizar la exactitud. Comparar history.csv y metrics.json por semilla. No mezclar ambos criterios en una misma selección ni consultar test para decidir.

```powershell
& $py train.py --data-dir $datos --output-dir "$serie-perdida" --models e_do02 t2 --monitor val_loss --seeds 1337 1338 1339
```

## 6. Congelar la elección

```powershell
& $py select_model.py --root $serie --models base e_do02 wd4 wd3 e_aug t1 t2 t3 t3b --seeds 1337 1338 1339
Import-Csv "$serie\resumen.csv" | Format-Table
Get-Content "$serie\selection.json"
& $py evaluate.py --data-dir $datos --root $serie
```

Se elige la mayor media de exactitud de validación, desempate por menor desviación muestral y nombre. Se usa siempre el checkpoint de la primera semilla indicada (1337), para evitar elegir la mejor semilla a posteriori. Una vez cerrado el directorio, el entrenamiento no añade experimentos a esa serie. No confundir la media de validación de tres modelos con la evaluación de un solo checkpoint.

## 7. Una sola evaluación final y predicción

**Ejecuta este bloque únicamente tras cerrar las decisiones anteriores.** Consume la reserva del reparto. El bloqueo en test_usado.json se crea antes de inferir. Si la máquina se interrumpe, revisa el estado y documenta el incidente antes de decidir cómo recuperar el informe. No borres el bloqueo para seguir ajustando.

```powershell
& $py evaluate.py --data-dir $datos --root $serie --final-test
$elegido = (Get-Content "$serie\selection.json" -Raw | ConvertFrom-Json).checkpoint
$informe = Join-Path (Split-Path (Join-Path $serie $elegido)) 'evaluacion_test'
Get-Content "$informe\report.json"
Import-Csv "$informe\predicciones.csv" | Where-Object correct -eq 'False' | Sort-Object { [double]$_.confidence } -Descending | Select-Object -First 10
```

Para una foto nueva, sustituir la ruta por la de la imagen:

```powershell
& $py predict.py 'C:\ruta\mi_flor.jpg' --root $serie
```

## 8. Preparar la entrega

- Guardar juntos selection.json, resumen.csv, por_semilla.csv, el manifiesto y el directorio del modelo elegido. Conservar los pesos fuera de Git.
- Incorporar a la memoria curvas, matriz, aciertos, errores, exactitud y F1 macro. Explicar el efecto del cambio de datos y la variación entre semillas. Atribuir las fotos de acuerdo con su licencia.
- Si se eligió la opción A, identificar el resultado como prueba interna sobre un corpus ya explorado. Si se eligió B, documentar adquisición, independencia y distribución de las nuevas escenas.
- No comparar décimas de exactitud como mejoras concluyentes ni prometer el 93,55 % histórico. Exportar la memoria tras disponer de resultados reales y revisar con el compañero.
