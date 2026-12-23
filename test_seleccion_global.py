"""La inferencia ordinaria debe respetar el cierre aunque cambie la serie local."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from exp_comun import global_checkpoint, selected
from prepare_data import sha256


class SeleccionGlobal(unittest.TestCase):
    def test_por_defecto(self):
        with patch("exp_comun.global_checkpoint", return_value=Path("t5")) as elegir:
            self.assertEqual(selected(None), Path("t5"))
            elegir.assert_called_once_with()

    def test_integridad_y_eleccion_explicita(self):
        with tempfile.TemporaryDirectory() as carpeta:
            root = Path(carpeta)
            reg = root / "informe/cierre/seleccion_global.json"
            reg.parent.mkdir(parents=True)
            serie = root / "outputs/ronda2"
            serie.mkdir(parents=True)
            t5, otro = serie / "t5", serie / "otro"
            t5.write_bytes(b"global")
            otro.write_bytes(b"local")
            reg.write_text(json.dumps(dict(serie="ronda2", checkpoint="t5", sha256=sha256(t5))))
            (serie / "selection.json").write_text(json.dumps(dict(checkpoint="otro", sha256=sha256(otro))))
            self.assertEqual(global_checkpoint(root), t5)
            self.assertEqual(selected(serie), otro)
            t5.write_bytes(b"modificado")
            with self.assertRaises(ValueError):
                global_checkpoint(root)
            t5.unlink()
            with self.assertRaises(FileNotFoundError):
                global_checkpoint(root)
