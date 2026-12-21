"""Genera un reparto nuevo sin sobrescribir datos. El manifiesto identifica cada ejecución."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

DEFAULT = Path("outputs/datos-v2")
CLASSES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
THRESHOLD = 0.955
# Falsos positivos revisados en Flowers. El cielo y el campo ocupan franjas
# parecidas pero las escenas son distintas. No se exceptúan nombres de archivo.
MEADOW = "da492792c8eca43fc6e31ab005b2182925bbb5ae3d6059c13c5546a9cded6ed2"
DISTINCT = {
    frozenset((MEADOW, "0e7170a7b19bed44ef306f0761b56fbe23a405ac8954c850fa6570257d8db370")),
    frozenset((MEADOW, "87ba42b3d4211ccf1383c37b9826fb2733e082f1e3ac050739deabcc3a11604c")),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan(root, source):
    folders = sorted(p.name for p in root.iterdir() if p.is_dir())
    if folders != CLASSES:
        raise ValueError(f"{root} debe contener {CLASSES}")
    for label in CLASSES:
        for path in sorted((root / label).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(path) as im:
                # Forzar la decodificación completa antes de crear ningún reparto.
                gray = im.convert("RGB").convert("L").resize((32, 32))
                vec = np.asarray(gray, dtype=np.float32).flatten()
            vec -= vec.mean()
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            row = dict(source=source, file=path.relative_to(root).as_posix(),
                       label=label, sha256=sha256(path), group="", split="")
            yield row, vec


def group_images(rows, vectors):
    """Componentes conexas de coincidencias exactas y de luminancia correlacionada."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []

    def join(i, j, method, score):
        a, b = find(i), find(j)
        if method != "distinct":
            parent[max(a, b)] = min(a, b)
        pairs.append(dict(first=rows[i]["source"] + "/" + rows[i]["file"],
                          second=rows[j]["source"] + "/" + rows[j]["file"],
                          method=method, score=round(float(score), 6)))

    seen = {}
    for i, row in enumerate(rows):
        j = seen.setdefault(row["sha256"], i)
        if i != j:
            join(j, i, "sha256", 1)
    # Bloques para no reservar una matriz cuadrada completa.
    for start in range(0, len(rows), 256):
        block = vectors[start:start + 256] @ vectors.T
        for offset, j in zip(*np.where(block >= THRESHOLD)):
            i, j = start + int(offset), int(j)
            if i < j and rows[i]["sha256"] != rows[j]["sha256"]:
                hashes = frozenset((rows[i]["sha256"], rows[j]["sha256"]))
                join(i, j, "distinct" if hashes in DISTINCT else "visual", block[offset, j])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        row["group"] = rows[find(i)]["sha256"]
        groups[row["group"]].append(row)
    return list(groups.values()), pairs


def assign(groups, seed, external):
    by_class = defaultdict(list)
    for group in groups:
        conflict = len({r["label"] for r in group}) != 1
        overlap = len({r["source"] for r in group}) != 1
        # Una escena cuenta una sola vez. Las coincidentes con la fuente externa
        # salen de ambos lados, aunque alguna copia lleve otra etiqueta.
        for r in group:
            r["split"] = "conflict" if conflict else "overlap" if overlap else "duplicate"
        if conflict or overlap:
            continue
        if group[0]["source"] == "external":
            group[0]["split"] = "test"
        else:
            by_class[group[0]["label"]].append(group[0])
    rng = random.Random(seed)
    for label in CLASSES:
        pool = by_class[label]
        rng.shuffle(pool)
        first = round(len(pool) * (0.9 if external else 0.8))
        last = len(pool) if external else round(len(pool) * 0.9)
        for i, row in enumerate(pool):
            row["split"] = "train" if i < first else "val" if i < last else "test"


def validate(rows):
    counts = Counter((r["split"], r["label"]) for r in rows)
    for split, minimum in [("train", 20), ("val", 5), ("test", 1)]:
        for label in CLASSES:
            if counts[split, label] < minimum:
                raise ValueError(f"Faltan imágenes en {split}/{label} (mínimo {minimum})")
    kept = [r for r in rows if r["split"] in ("train", "val", "test")]
    for field in ("group", "sha256"):
        if len({r[field] for r in kept}) != len(kept):
            raise ValueError(f"Escena repetida en el reparto ({field})")


def prepare(source, dest, seed=1337, external=None):
    if dest.exists():
        raise FileExistsError(f"Elige otro destino para conservar {dest}")
    roots = {"flowers": source}
    if external:
        roots["external"] = external
    rows, vectors = zip(*(item for name, root in roots.items() for item in scan(root, name)))
    groups, pairs = group_images(rows, np.stack(vectors))
    assign(groups, seed, bool(external))
    validate(rows)
    dest.mkdir(parents=True)
    for name, root in roots.items():
        if (root / "LICENSE.txt").exists():
            shutil.copyfile(root / "LICENSE.txt", dest / f"{name}_LICENSE.txt")
    for r in rows:
        if r["split"] in ("train", "val", "test"):
            target = dest / r["split"] / r["file"]
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(roots[r["source"]] / r["file"], target)
    if pairs:
        write_csv(dest / "pairs.csv", pairs)
    write_csv(dest / "manifest.csv", rows)
    info = dict(seed=seed, threshold=THRESHOLD, external=bool(external),
                counts=dict(Counter(r["split"] for r in rows)),
                manifest=sha256(dest / "manifest.csv"))
    (dest / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)
    return info


def verify(root, splits):
    info = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if info["manifest"] != sha256(root / "manifest.csv"):
        raise ValueError("El manifiesto ha cambiado")
    with (root / "manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    for split in splits:
        folder = root / split
        files = {r["file"]: r["sha256"] for r in rows if r["split"] == split}
        # Finder guarda preferencias de visualización junto a las imágenes.
        actual = {p.relative_to(folder).as_posix(): sha256(p) for p in folder.rglob("*")
                  if p.is_file() and p.name != ".DS_Store"}
        if actual != files:
            raise ValueError(f"Contenido diferente del manifiesto en {split}")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT)
    parser.add_argument("--external-test", type=Path)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    prepare(args.source, args.data_dir, args.seed, args.external_test)
