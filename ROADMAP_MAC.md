# Entrenar en Mac con chip M · FSI

> **Guía histórica.** La [selección global](informe/cierre/README.md) ya está cerrada con T5 de la segunda ronda. Dejad el test reservado. No ejecutéis el paso 8 desde otra copia del proyecto.

Guía para los dos portátiles Apple Silicon. Ejecutad los bloques en **Terminal (zsh)** desde la raíz del repositorio. Cada Mac tendrá su propio entorno, fotos y pesos. Para empezar, seguid los pasos 1–5. El paso 8 corresponde a una sola persona.

## 1. Acordar cómo repartir el trabajo

| Equipo | Tarea sugerida | Entrega |
| --- | --- | --- |
| Mac A | Serie principal de nueve modelos y tres semillas | Comparativa, selección por validación y, si se acuerda, evaluación final |
| Mac B | Repetición independiente de los cuatro modelos principales | Segunda comparativa de validación y análisis de las diferencias |

Si la RTX 4070 hace la serie principal, ambos Mac pueden usar la ruta corta o repartirse las pruebas opcionales. **Decidid de antemano qué equipo hará el único test.** El archivo de bloqueo es local. No impide que otro clon consulte las mismas fotos.

No mezclar pesos ni carpetas de ejecuciones entre máquinas. El código identifica ambos chips como `mps` aunque sean modelos diferentes. Para la comparación principal, mantened todos sus candidatos en un mismo equipo. Para contrastar los resultados entre portátiles, compartid los CSV junto con los datos de entorno del paso 3.

## 2. Obtener el proyecto e instalar Python una vez por Mac

El repositorio es privado. Cada persona necesita acceso con su cuenta de GitHub. Si falta Git, ejecutad `xcode-select --install` y terminad la instalación antes de continuar. Usad Python 3.13 estándar para ARM64, disponible en [Python para macOS](https://www.python.org/downloads/macos/).

```zsh
uname -m
git --version
python3.13 -c 'import platform, sys; print(sys.version, platform.machine()); assert platform.machine() == "arm64"'
```

Ambas comprobaciones de arquitectura deben indicar `arm64`. Si aparece `x86_64`, comprobad que Terminal se abre sin Rosetta y que habéis instalado el Python universal2 o ARM64.

Para un primer clon, en una carpeta nueva:

```zsh
cd "$HOME"
git clone --branch mejora/cnn-reproducible https://github.com/Aleeeh/fsi-trabajo2.git fsi-cnn-mac
cd "$HOME/fsi-cnn-mac"
git status -sb
git rev-parse --short HEAD
```

Si ya existe el clon de esta guía, entrad en él y comprobad `git status -sb`. Con el árbol limpio, antes de empezar una serie podéis usar `git fetch origin`, `git switch mejora/cnn-reproducible` y `git pull --ff-only`. No cambiéis de versión a mitad de una serie. Comprobad que ambos tenéis el mismo commit.

```zsh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Usad el índice normal de paquetes. [PyTorch para macOS](https://pytorch.org/get-started/previous-versions/#v260) instala torch 2.6.0 y torchvision 0.21.0 sin CUDA. No copiéis el entorno virtual del PC ni el del compañero.

## 3. Configurar cada sesión y comprobar la GPU

**Al abrir una nueva Terminal**, repetid este bloque. En el segundo portátil cambiad `mac-a` por `mac-b`. Si usáis otra ruta para el clon, ajustad la primera línea. El identificador de equipo se utiliza para las carpetas de salida.

```zsh
cd "$HOME/fsi-cnn-mac"
source .venv/bin/activate
equipo=mac-a
datos=outputs/datos-v2
serie="outputs/serie-$equipo"
lote=32
workers=0
python -c 'import torch, torchvision; from modelo import device; print(torch.__version__, torchvision.__version__, device); assert torch.backends.mps.is_available() and device.type == "mps", "MPS no disponible"; print((torch.ones(3, device=device) * 2).cpu())'
```

Esperad `mps` y un tensor con tres doses. La prueba ejecuta una operación en la GPU. Si falla, revisad la sección de incidencias antes de empezar. El proyecto selecciona MPS automáticamente cuando está disponible. [Cómo funciona MPS en PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html).

## 4. Descargar y preparar las fotos una vez

Git incluye el manifiesto, pero los JPG se descargan en cada portátil. Si ya tenéis `outputs/datos-v2/dataset.json`, saltad directamente a la comprobación. Estos comandos usan el reparto interno. Si habéis acordado una prueba externa, consultad la nota al final de este paso **antes** de generar datos.

```zsh
mkdir -p downloads
curl --fail --location --retry 3 https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz -o downloads/flower_photos.tgz
tar -xzf downloads/flower_photos.tgz -C downloads
python prepare_data.py downloads/flower_photos --data-dir "$datos" --seed 1337
```

Comprobación de las imágenes de entrenamiento y validación y de la huella del reparto:

```zsh
python -c 'import sys; from pathlib import Path; from prepare_data import verify, sha256; info=verify(Path(sys.argv[1]), ("train","val")); print(info); assert info["manifest"] == sha256(Path("auditoria/manifest.csv")), "El reparto difiere del versionado"' "$datos"
```

Deben quedar **2.922 imágenes de entrenamiento, 365 de validación y 365 de prueba**. Si la huella difiere, no sigáis con el entrenamiento. Comparad los manifiestos con `diff -u auditoria/manifest.csv "$datos/manifest.csv" | head -40`. Revisad la fuente, el commit y las versiones. El preparador conserva las carpetas existentes.

**Prueba externa opcional.** Si disponéis de fotos nuevas con las cinco clases, seguid los criterios del [apartado 2 de la guía general](ROADMAP.md#2-elegir-el-alcance-de-la-prueba-antes-de-entrenar). Tras extraer el archivo original, usad `datos=outputs/datos-externos`, `serie="outputs/externa-$equipo"` y `python prepare_data.py downloads/flower_photos --external-test ../fotos_nuevas --data-dir "$datos"`. Repetid esas variables en cada sesión. En este caso compartid la misma fuente externa y comparad `shasum -a 256 "$datos/manifest.csv"` entre los dos equipos, en lugar de exigir la huella interna.

## 5. Hacer una prueba rápida y registrar el entorno

Conectad el cargador y mantened la tapa abierta. La primera ResNet necesita conexión para descargar pesos de ImageNet. Los tests automáticos utilizan imágenes sintéticas. La prueba breve usa 20 imágenes de train y 20 de validación por fase, sin consultar el test real.

```zsh
python -m unittest -v test_pipeline
python train.py --data-dir "$datos" --output-dir "$serie/verificacion" --models base e_do02 t2 t3b --seeds 1337 --batch-size "$lote" --workers "$workers" --smoke
```

Si se completan todas las fases y se muestra `mps`, guardad la configuración antes del primer entrenamiento largo. Para la híbrida, añadid `hybrid` a la lista de modelos de la prueba breve. Elegid el tamaño de lote definitivo antes de continuar.

```zsh
mkdir -p "$serie"
{
  git rev-parse HEAD
  sw_vers -productVersion
  sysctl -n machdep.cpu.brand_string
  python --version
  python -m pip freeze
  shasum -a 256 "$datos/manifest.csv"
  echo "lote=$lote workers=$workers fallback=${PYTORCH_ENABLE_MPS_FALLBACK:-0}"
} > "$serie/entorno.txt"
```

## 6. Entrenar por bloques

Los comandos siguientes usan `caffeinate -i` durante cada ejecución para evitar el reposo por inactividad. Si se interrumpe una serie, recuperad las variables del paso 3 y repetid el comando. Se omiten los trabajos completos compatibles. Una ejecución incompleta vuelve a empezar. No lancéis dos bloques simultáneos sobre la misma carpeta.

**Ambos Mac · ruta corta.** Cuatro modelos y tres semillas, 12 ejecuciones. T2 y T3b entrenan internamente el extractor antes de ajustar el último bloque. Podéis parar después de cada comando.

```zsh
caffeinate -i python train.py --data-dir "$datos" --output-dir "$serie" --models base e_do02 --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
caffeinate -i python train.py --data-dir "$datos" --output-dir "$serie" --models t2 t3b --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
```

**Mac principal · completar la serie completa.** Cinco modelos adicionales para un total de 27 ejecuciones. Incluye regularización de pesos, aumento en la CNN y extractores de ResNet18.

```zsh
caffeinate -i python train.py --data-dir "$datos" --output-dir "$serie" --models wd4 wd3 e_aug --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
caffeinate -i python train.py --data-dir "$datos" --output-dir "$serie" --models t1 t3 --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
```

**Opcional · arquitectura híbrida y parada por pérdida.** La primera orden añade una candidata. La segunda utiliza otra carpeta porque cambia el criterio de selección de época.

```zsh
caffeinate -i python train.py --data-dir "$datos" --output-dir "$serie" --models hybrid --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
caffeinate -i python train.py --data-dir "$datos" --output-dir "${serie}-perdida" --models e_do02 t2 --monitor val_loss --seeds 1337 1338 1339 --batch-size "$lote" --workers "$workers"
```

## 7. Analizar validación y cerrar la serie

Antes del cierre podéis revisar las curvas y los errores de cualquier ejecución. `evaluate.py` usa validación por defecto.

```zsh
python evaluate.py --data-dir "$datos" --checkpoint "$serie/t2_s1337/model.pth"
open "$serie/t2_s1337/curvas.png"
open "$serie/t2_s1337/evaluacion_val/matriz.png"
```

**Escoged exactamente una de las dos órdenes siguientes por serie.** La selección cierra esa carpeta para entrenamientos posteriores. Si queréis incluir la híbrida, añadid `hybrid` antes de `--seeds` tras completar sus tres semillas.

Ruta corta:

```zsh
python select_model.py --root "$serie" --models base e_do02 t2 t3b --seeds 1337 1338 1339
```

Ruta completa:

```zsh
python select_model.py --root "$serie" --models base e_do02 wd4 wd3 e_aug t1 t2 t3 t3b --seeds 1337 1338 1339
```

Cada persona puede preparar un archivo para compartir con el compañero. Incluye métricas y contexto de ejecución, sin fotos ni pesos.

```zsh
cat "$serie/resumen.csv"
tar -czf "${serie}-validacion.tgz" -C "$serie" entorno.txt por_semilla.csv resumen.csv selection.json
```

Comparad las medias y la dispersión de validación de los cuatro modelos comunes. Aunque coincidan las semillas, puede haber variación entre chips o versiones. El equipo de réplica termina aquí. La decisión principal se toma en la serie acordada, sin elegir el portátil cuyo resultado salga mejor.

## 8. Solo el equipo designado · prueba final

Si el PC con Windows hará el test, omitid este bloque en ambos Mac. La orden evalúa el checkpoint de la primera semilla indicada para el modelo elegido por validación. Guardad la salida. No repitáis el test desde otro clon.

```zsh
python evaluate.py --data-dir "$datos" --root "$serie" --final-test
python -c 'import json,sys; from pathlib import Path; r=Path(sys.argv[1]); p=r/json.loads((r/"selection.json").read_text())["checkpoint"]; print((p.parent/"evaluacion_test"/"report.json").read_text())' "$serie"
```

Para clasificar una foto nueva después de la selección, sustituid el nombre del archivo:

```zsh
python predict.py "$HOME/Pictures/mi_flor.jpg" --root "$serie"
```

## Incidencias habituales

- **Memoria insuficiente.** Conservar `workers=0`, bajar a `lote=16` o `lote=8` y usar una carpeta nueva, por ejemplo `serie="outputs/serie-$equipo-lote$lote"`. Repetir la verificación y mantener el mismo lote para toda la serie. Si queréis comparar ambos Mac, acordad el mismo lote.
- **Operación no implementada en MPS.** Antes de iniciar Python, probar `export PYTORCH_ENABLE_MPS_FALLBACK=1` y repetir la prueba breve en una carpeta nueva. [PyTorch permite delegar algunas operaciones en CPU](https://docs.pytorch.org/docs/stable/mps_environment_variables.html). Este ajuste no resuelve todos los casos. Registrad el cambio y mantenedlo durante toda la serie. Para retirarlo, usad `unset PYTORCH_ENABLE_MPS_FALLBACK`.
- **Aparece cpu o falla el determinismo.** Revisad la arquitectura, la versión de macOS y el entorno activo. Si persiste un error de MPS, guardad el mensaje y continuad la serie principal en el equipo verificado. Evitad desactivar el determinismo durante una comparación.
- **No aparece la carpeta de resultados en GitHub.** Es intencionado. `outputs/`, `.venv/` y `downloads/` son locales. Guardad los pesos y el manifiesto junto con cada informe.
