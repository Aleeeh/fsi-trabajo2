"""Pruebas con ejemplos de entrenamiento y una huella ficticia."""
import hashlib
import unittest
from unittest.mock import patch

from demo_flores import CLASES, WEB, cargar, clasificar


class DemoTests(unittest.TestCase):
    def test_reservada(self):
        foto = b"ejemplo reservado simulado"
        with patch("demo_flores.predict_image") as predict:
            with self.assertRaisesRegex(ValueError, "pertenece a la prueba final"):
                clasificar(foto, None, {hashlib.sha256(foto).hexdigest()})
            predict.assert_not_called()

    def test_invalida(self):
        with self.assertRaisesRegex(ValueError, "leer"):
            clasificar(b"archivo incorrecto", None, set())

    def test_ejemplos(self):
        from demo_flores import ROOT
        if not (ROOT / "outputs/ronda2/t5_s1337/model.pth").is_file():
            self.skipTest("Faltan los pesos locales")
        modelo = cargar()
        for clase in CLASES:
            data = (WEB / "ejemplos" / (clase + ".jpg")).read_bytes()
            p = clasificar(data, *modelo)
            self.assertEqual(set(p), set(CLASES))
            self.assertAlmostEqual(sum(p.values()), 1, places=5)
            self.assertTrue(all(0 <= v <= 1 for v in p.values()))
