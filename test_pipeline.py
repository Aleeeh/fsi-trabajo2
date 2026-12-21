"""Pruebas con imágenes sintéticas. Nunca tocan el reparto real."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import json

import numpy as np
from PIL import Image
import torch

from prepare_data import CLASSES, prepare, verify, group_images, assign
from train import experiment
from select_model import select
from evaluate import evaluate
from exp_comun import selected
from predict import predict


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.source = self.root / "src"
        self.series = self.root / "series"
        self.rng = np.random.default_rng(42)
        self.photos(self.source, 50)
        torch.set_num_threads(2)

    def photos(self, root, n):
        for label in CLASSES:
            (root / label).mkdir(parents=True)
            for i in range(n):
                im = self.rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
                Image.fromarray(im).save(root / label / f"{i}.png")

    def test_duplicates(self):
        rows = [dict(sha256=str(i), source="flowers", file=str(i), label="roses")
                for i in range(3)]
        # A y C solo se relacionan a través de B.
        vec = np.array([[np.cos(x), np.sin(x)] for x in (0, 0.2, 0.4)])
        groups, pairs = group_images(rows, vec)
        self.assertEqual((len(groups), len(pairs)), (1, 2))
        assign(groups, 0, False)
        self.assertEqual(sum(r["split"] == "duplicate" for r in rows), 2)
        rows[1]["label"] = "tulips"
        assign(groups, 0, False)
        self.assertTrue(all(r["split"] == "conflict" for r in rows))

    def test_external(self):
        external = self.root / "extra"
        self.photos(external, 3)
        (external / "roses/copy.png").write_bytes((self.source / "roses/0.png").read_bytes())
        info = prepare(self.source, self.data, external=external)
        self.assertEqual(info["counts"]["test"], 15)
        self.assertEqual(info["counts"]["overlap"], 2)
        self.assertEqual(verify(self.data, ("train", "val", "test")), info)
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.data)

    def test_workflow(self):
        info = prepare(self.source, self.data)
        self.assertEqual(info, prepare(self.source, self.root / "copy"))
        args = SimpleNamespace(epochs=1, batch_size=10, patience=2, workers=0,
                               data_dir=self.data, output_dir=self.series,
                               smoke=False, monitor="val_loss")
        # Entrenar y seleccionar sigue funcionando incluso sin carpeta de prueba.
        test = self.data / "test"
        saved = self.root / "reserved"
        test.rename(saved)
        for seed in [11, 12]:
            experiment(args, "base", seed, info)
        with self.assertRaises(ValueError):
            select(self.series, ["base"], [11, 11])
        select(self.series, ["base"], [11, 12])
        path = selected(self.series)
        self.assertIn("base_s11", str(path))
        result = predict(self.source / "roses/0.png", path)
        self.assertAlmostEqual(sum(v for _, v in result), 1, places=5)
        self.assertEqual(evaluate(self.series, self.data)["split"], "val")
        saved.rename(test)
        with self.assertRaises(ValueError):
            evaluate(self.series, self.data, True, path)
        self.assertEqual(evaluate(self.series, self.data, True)["split"], "test")
        with self.assertRaises(ValueError):
            evaluate(self.series, self.data, True)
        path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            selected(self.series)
        next((self.data / "train").rglob("*.png")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify(self.data, ("train",))

    def test_finder_metadata(self):
        info = prepare(self.source, self.data)
        folder = self.data / "train" / "roses"
        (folder / ".DS_Store").write_bytes(b"Finder")
        self.assertEqual(verify(self.data, ("train",)), info)
        (folder / "extra.jpg").write_bytes(b"unexpected")
        with self.assertRaises(ValueError):
            verify(self.data, ("train",))

    def test_smoke_rejected(self):
        folder = self.series / "base_s1"
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({"meta": {"smoke": True}, "best": {}}))
        with self.assertRaises(ValueError):
            select(self.series, ["base"], [1, 2])


if __name__ == "__main__":
    unittest.main()
