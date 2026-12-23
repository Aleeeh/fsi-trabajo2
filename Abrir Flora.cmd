@echo off
setlocal
pushd "%~dp0" || exit /b 1
title Flora - Clasificador de flores
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "ENV=.venv-flora-windows"
set "PY=%ENV%\Scripts\python.exe"
set "REQ=requirements.txt"
set "MODE=--abrir"
if /i "%~1"=="--sin-navegador" set "MODE="
echo FLORA - Clasificacion local de cinco tipos de flores
if not exist "outputs\ronda2\t5_s1337\model.pth" goto incompleto
if not exist "demo\index.html" goto incompleto
if not exist "%REQ%" goto incompleto
if not exist "%PY%" goto crear
"%PY%" -c "import sys; sys.exit(sys.version_info[:2] != (3,13))" >nul 2>&1
if not errorlevel 1 goto preparar
:crear
echo Preparando un entorno de Python 3.13 de 64 bits...
py -3.13 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto alternativo
py -3.13 -m venv "%ENV%"
if errorlevel 1 goto fallo
goto preparar
:alternativo
python -c "import sys,struct; assert sys.version_info[:2] == (3,13) and struct.calcsize('P') == 8" >nul 2>&1
if errorlevel 1 goto sinpython
python -m venv "%ENV%"
if errorlevel 1 goto fallo
:preparar
fc /b "%REQ%" "%ENV%\flora-instalado.txt" >nul 2>&1
if not errorlevel 1 goto abrir
echo Instalando dependencias. Se necesita Internet la primera vez.
"%PY%" -m pip install --disable-pip-version-check --only-binary=:all: -r "%REQ%"
if errorlevel 1 goto fallo
"%PY%" -m pip check
if errorlevel 1 goto fallo
copy /y "%REQ%" "%ENV%\flora-instalado.txt" >nul
if errorlevel 1 goto fallo
:abrir
echo Mantenga esta ventana abierta. Para salir pulse Ctrl+C.
"%PY%" -X utf8 demo_flores.py --puerto 0 %MODE%
if errorlevel 1 goto fallo
popd
exit /b 0
:sinpython
echo Instale Python 3.13 de 64 bits desde https://www.python.org/downloads/windows/
echo Active "Add Python to PATH" y vuelva a abrir Flora.
goto fallo
:incompleto
echo Descomprima Flora-Windows.zip completo, con el modelo T5 incluido.
:fallo
echo Compruebe los mensajes anteriores y los permisos de escritura en la carpeta Flora.
if defined MODE pause
popd
exit /b 1
