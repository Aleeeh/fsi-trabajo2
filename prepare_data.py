import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
SEED = 1337
SPLITS = ("train", "val", "test")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Reparte las fotos por clase en train (80 %), val (10 %) y test (10 %)."
    )
    parser.add_argument("source", type=Path, help="Carpeta con una subcarpeta por clase.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    classes = sorted(p.name for p in args.source.iterdir() if p.is_dir())
    files = {name: sorted((args.source / name).glob("*.jpg")) for name in classes}

    labels_by_hash = defaultdict(set)
    hashes = {}
    for name in classes:
        for path in files[name]:
            hashes[path] = sha256(path)
            labels_by_hash[hashes[path]].add(name)
    contradictory = {h for h, labels in labels_by_hash.items() if len(labels) > 1}

    for split in SPLITS:
        for name in classes:
            target = args.data_dir / split / name
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True)

    rng = random.Random(SEED)
    print(f"{'Clase':<12}{'train':>7}{'val':>7}{'test':>7}{'total':>7}")
    for name in classes:
        groups = defaultdict(list)
        for path in files[name]:
            if hashes[path] in contradictory:
                print(f"Excluido por etiquetas contradictorias: {name}/{path.name}")
            else:
                groups[hashes[path]].append(path)
        ordered = list(groups.values())
        rng.shuffle(ordered)

        total = sum(len(group) for group in ordered)
        cuts = (round(total * 0.8), round(total * 0.9))
        counts = dict.fromkeys(SPLITS, 0)
        position = 0
        for group in ordered:
            split = "train" if position < cuts[0] else "val" if position < cuts[1] else "test"
            for path in group:
                shutil.copy2(path, args.data_dir / split / name / path.name)
            counts[split] += len(group)
            position += len(group)
        print(f"{name:<12}{counts['train']:>7}{counts['val']:>7}{counts['test']:>7}{total:>7}")


if __name__ == "__main__":
    main()
