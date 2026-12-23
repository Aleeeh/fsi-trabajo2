#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ ! -f outputs/ronda2/t5_s1337/model.pth ]; then
    echo "Faltan los pesos T5. Descarga Flora-Mac.zip desde la publicación de GitHub indicada en DEMO.md."
    exit 1
fi

if [ "$(uname -m)" = arm64 ]; then
    version=3.13
    requisitos=requirements.txt
elif [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" = 1 ]; then
    echo "En un Mac con chip M, abre Terminal sin Rosetta y vuelve a iniciar Flora."
    exit 1
else
    version=3.11
    requisitos=requirements-demo-intel.txt
fi
python="python$version"
if ! command -v "$python" >/dev/null 2>&1; then
    python="/Library/Frameworks/Python.framework/Versions/$version/bin/python$version"
fi
if [ ! -x "$(command -v "$python" || true)" ]; then
    echo "Instala Python $version desde https://www.python.org/downloads/macos/ y vuelve a abrir Flora."
    exit 1
fi

envdir=".venv-flora-$version"
if [ ! -x "$envdir/bin/python" ]; then
    "$python" -m venv "$envdir"
fi
py="$envdir/bin/python"
if ! cmp -s "$requisitos" "$envdir/instalados.txt"; then
    echo "Preparando las dependencias de Flora. La primera vez hace falta Internet."
    "$py" -m pip install --only-binary=:all: -r "$requisitos"
    "$py" -m pip check
    cp "$requisitos" "$envdir/instalados.txt"
fi

echo "Iniciando Flora. Deja esta ventana abierta. Pulsa Ctrl+C para terminar."
exec "$py" demo_flores.py --abrir --puerto 0
