# Memoria de FSI · Práctica 2

En Overleaf, crea un proyecto mediante «Subir proyecto», selecciona el ZIP y usa **main.tex** como documento principal con **XeLaTeX**. En local, ejecuta `tectonic main.tex` o compila dos veces con XeLaTeX para actualizar el índice.

## Edición

- `datos.tex` contiene los autores, el curso y el estado del documento.
- `capitulos/` separa la portada, los datos, el método, los ensayos, el análisis, el protocolo de prueba y los anexos.
- `resultados.tex` contiene una fila por configuración y ronda, con tres semillas por fila. Conserva la última orden de cierre de tabla.
- `figuras/` contiene las figuras en PDF. Se pueden sustituir sin cambiar el texto si se conservan los nombres.
- `creditos.tex` identifica las fotografías. Actualiza los créditos si cambias las imágenes.
- `estilo.tex` define tipografía, colores, pies y geometría.

## Antes de entregar

Revisad la autoría y las conclusiones. El documento se compila sin pesos, sin dataset y sin ejecutar Python. El capítulo 15 (archivo `capitulos/05-prueba.tex`) deja documentado el protocolo de prueba. Cuando se autorice y complete la evaluación, incorporad el resultado real del archivo elegido en ese capítulo, revisad el resumen y actualizad el estado en la portada. Las cifras actuales son de validación.
