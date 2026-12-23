# Flora · Demostración local

## Mac · Paquete con el modelo incluido

1. Descarga [Flora-Mac.zip](https://github.com/Aleeeh/fsi-trabajo2/releases/download/entrega-final-v2/Flora-Mac.zip). Elige ese archivo en lugar del código fuente automático de GitHub. Incluye los pesos T5 y cinco ejemplos de entrenamiento. No hace falta descargar el dataset ni entrenar.
2. En «Acerca de este Mac», comprueba el chip. Usa [Python para macOS](https://www.python.org/downloads/macos/) **3.13** para Apple Silicon (M1 o posterior, sin Rosetta) o **3.11** para Intel. Si ya tienes esa versión, puedes continuar.
3. Descomprime y mueve la carpeta Flora a su ubicación definitiva. Haz doble clic en **Abrir Flora.command**. El primer inicio instala las dependencias en un entorno exclusivo de la carpeta y necesita Internet. Los siguientes inicios reutilizan ese entorno.
4. Si el archivo carece de permiso de ejecución, abre Terminal en la carpeta Flora y ejecuta `bash "Abrir Flora.command"`. Si macOS muestra una advertencia, verifica la procedencia de la descarga antes de continuar. Si falla la verificación SSL de pip tras instalar Python desde python.org, usa el asistente Install Certificates.command de esa versión de Python.
5. Se abrirá una página local. Si el navegador no se abre, copia la dirección que muestra Terminal. Mantén la ventana abierta y pulsa Ctrl+C para detener la demostración. En Mac, pega fotos con ⌘+V. Para imágenes HEIC, usa Vista Previa → Archivo → Exportar → JPEG.

El lanzador usa el entorno original en Apple Silicon y versiones específicas para Intel. Las dependencias se han comprobado mediante resolución de paquetes para macOS 14. La inferencia se ha probado en Windows. El equipo confirmó el funcionamiento de Flora v2 en Mac. La entrega actual conserva el lanzador y añade el resultado final a la interfaz.

## Windows · Paquete con el modelo incluido

1. Descarga [Flora-Windows.zip con T5 incluido](https://github.com/Aleeeh/fsi-trabajo2/releases/download/flora-windows/Flora-Windows.zip). El ZIP automático de código fuente de GitHub carece de los pesos.
2. Instala [Python 3.13 de 64 bits](https://www.python.org/downloads/windows/) si aún no lo tienes y marca «Add Python to PATH».
3. Extrae todo el ZIP en una carpeta con permisos de escritura y haz doble clic en **Abrir Flora.cmd**. La primera vez necesita Internet para instalar las dependencias en un entorno propio.
4. Si el navegador no se abre, copia la dirección local de la consola. Mantén esa ventana abierta y pulsa Ctrl+C para terminar.

## Desde un clon del repositorio

Prepara el entorno Python del proyecto y extrae [los pesos de la segunda ronda, semilla 1337](https://github.com/Aleeeh/fsi-trabajo2/releases/download/ronda2-30/pesos-ronda2-1337.zip) en la raíz del repositorio. Basta con conservar `outputs/ronda2/t5_s1337/model.pth`. Desde esa raíz, ejecuta `python demo_flores.py --abrir`. El puerto predeterminado es 8765. Se puede usar `--puerto 0` para elegir uno libre.

## Para la defensa

1. Carga una fotografía externa de una flor, arrástrala a la página o pégala desde el portapapeles. Se aceptan JPEG, PNG y WebP fijos de hasta 15 MB y 32 megapíxeles. Convierte HEIC a JPEG antes de usarlo.
2. Lee la predicción principal y las cinco puntuaciones. Prueba después otro encuadre de la misma escena. Los valores redondeados pueden no sumar exactamente 100 %.
3. Explica que softmax distribuye la probabilidad entre cinco clases. Aunque la imagen sea de una especie desconocida, la red escogerá una de esas cinco. Los ejemplos incluidos son de entrenamiento y sirven para ilustrar la interfaz.
4. Abre «Sobre el modelo» para revisar los datos de validación y los créditos.

El servicio se enlaza únicamente a 127.0.0.1. Recibe una imagen por petición, aplica la orientación EXIF, compone la transparencia sobre blanco y usa la transformación determinista del modelo. No escribe fotos ni predicciones en disco. La demo no llama al evaluador y bloquea los archivos cuya huella coincide con una imagen reservada del manifiesto. El bloqueo no detecta archivos modificados o recomprimidos. No uses fotos de la partición de prueba.

Los cinco ejemplos proceden de [TensorFlow Flowers](informe/v2/flowers_LICENSE.txt), con atribución en la interfaz bajo CC BY 2.0.
