"""Pruebas del cierre con informes versionados, sin acceso al dataset ni a la GPU."""
import csv
import json
import unittest

from comparar_rondas import BASE, RONDAS, SEMILLAS, comparar


class Cierre(unittest.TestCase):
    def test_decision_global(self):
        ranking = comparar()
        cierre = BASE / "informe/cierre"
        decision = json.loads((cierre / "seleccion_global.json").read_text())
        self.assertEqual(len(ranking), 19)
        self.assertEqual(decision["validacion"], ranking[0])
        self.assertEqual(decision["semilla"], SEMILLAS[0])
        serie = decision["serie"]
        local = json.loads((cierre / serie / "selection.json").read_text())
        self.assertEqual(local["checkpoint"], decision["checkpoint"])
        self.assertEqual(local["sha256"], decision["sha256"])
        self.assertEqual(local["winner"]["model"], ranking[0]["modelo"])
        self.assertEqual(local["protocol"]["manifest"], decision["manifest"])

    def test_columnas_y_recuento(self):
        total = 0
        for serie, _, modelos in RONDAS:
            archivo = BASE / "informe/cierre" / serie / "por_semilla.csv"
            with archivo.open(encoding="utf-8-sig") as file:
                filas = list(csv.DictReader(file))
            self.assertEqual(len(filas), len(modelos.split()) * len(SEMILLAS))
            total += len(filas)
            for fila in filas:
                if fila["model"] in ("t5", "t6", "t7"):
                    self.assertGreater(float(fila["lr_layer4"]), 0)
                    self.assertGreater(float(fila["lr_fc"]), 0)
                else:
                    self.assertFalse(fila.get("lr_layer4"))
                    self.assertFalse(fila.get("lr_fc"))
        self.assertEqual(total, 63)


if __name__ == "__main__":
    unittest.main()
