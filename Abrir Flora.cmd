@echo off
cd /d "%~dp0"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
if exist "..\venv_gpu\Scripts\python.exe" set "PYTHON=..\venv_gpu\Scripts\python.exe"
echo Abriendo Flora. Mantenga esta ventana abierta mientras usa la demo.
"%PYTHON%" -X utf8 demo_flores.py --abrir --puerto 0
if errorlevel 1 pause
