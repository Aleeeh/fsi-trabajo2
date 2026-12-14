import argparse
import json
from pathlib import Path

from tensorflow import keras

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Predice la clase de una foto de flor.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    model = keras.models.load_model(args.output_dir / "model.keras")
    class_names = json.loads(
        (args.output_dir / "class_names.json").read_text(encoding="utf-8")
    )
    image = keras.utils.load_img(
        args.image, target_size=model.input_shape[1:3], interpolation="bilinear"
    )
    pixels = keras.utils.img_to_array(image)
    probabilities = model(pixels[None, ...], training=False).numpy()[0]
    index = int(probabilities.argmax())
    print(f"{class_names[index]} ({probabilities[index]:.1%})")


if __name__ == "__main__":
    main()
