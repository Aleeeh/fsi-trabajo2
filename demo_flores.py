"""Demostración local de T5. Solo recibe bytes de una foto individual."""
import argparse
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import webbrowser

from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from modelo import restore
from predict import predict_image

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "demo"
CLASES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
LIMITE = 15 * 1024**2
ARCHIVOS = {"/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8")}
for clase in CLASES:
    ruta = f"ejemplos/{clase}.jpg"
    ARCHIVOS["/" + ruta] = (ruta, "image/jpeg")


def cargar():
    decision = json.loads((ROOT / "informe/cierre/seleccion_global.json").read_text())
    path = ROOT / "outputs" / decision["serie"] / decision["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Faltan los pesos T5. Consulta DEMO.md. Ruta esperada: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != decision["sha256"]:
        raise ValueError("Los pesos no corresponden al cierre de la práctica.")
    manifest = ROOT / "auditoria/manifest.csv"
    # En Windows Git puede cambiar los finales de línea de la copia del manifiesto.
    with manifest.open(encoding="utf-8-sig") as file:
        reservadas = {r["sha256"] for r in csv.DictReader(file) if r["split"] == "test"}
    if len(reservadas) != 365:
        raise ValueError("No se pudo verificar el registro de fotos reservadas.")
    loaded = restore(path)
    meta = loaded[2]
    if (meta["model"], meta["seed"], meta["manifest"], tuple(meta["classes"])) != (
            "t5", 1337, decision["manifest"], CLASES):
        raise ValueError("Los metadatos de T5 no coinciden con la selección.")
    return loaded, reservadas


def clasificar(data, loaded, reservadas):
    if hashlib.sha256(data).hexdigest() in reservadas:
        raise ValueError("Esta foto está reservada para la prueba final. Elige otra.")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 32_000_000 or getattr(im, "is_animated", False):
                raise ValueError("Usa una foto fija de hasta 32 megapíxeles.")
            foto = ImageOps.exif_transpose(im)
            if foto.has_transparency_data:
                rgba = foto.convert("RGBA")
                foto = Image.new("RGB", rgba.size, "white")
                foto.paste(rgba, mask=rgba.getchannel("A"))
            return dict(predict_image(foto, loaded))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("No se pudo leer la foto. Usa JPG, PNG o WebP.") from exc


class Demo(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def responder(self, data, tipo="application/json", status=200):
        if tipo == "application/json":
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

    def do_GET(self):
        if not self.local() or self.path not in ARCHIVOS:
            return self.responder({}, status=404)
        path, tipo = ARCHIVOS[self.path]
        self.responder((WEB / path).read_bytes(), tipo)

    def do_POST(self):
        if not self.local() or self.path != "/clasificar" or self.headers.get("X-Flora") != "1":
            return self.responder({}, status=403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 0 < n <= LIMITE:
            return self.responder({"error": "La foto debe ocupar como máximo 15 MB."}, status=413)
        try:
            with self.server.lock:
                result = clasificar(self.rfile.read(n), *self.server.modelo)
        except ValueError as exc:
            return self.responder({"error": str(exc)}, status=400)
        self.responder(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--puerto", type=int, default=8765)
    parser.add_argument("--abrir", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with ThreadingHTTPServer(("127.0.0.1", args.puerto), Demo) as server:
        server.lock = threading.Lock()
        server.modelo = cargar()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Flora disponible en {url} · Ctrl+C para salir", flush=True)
        if args.abrir:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
