from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from neural.inference.runtime import TorchNeuralAssist


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict probable wound type with an AZH/UWM classifier.")
    parser.add_argument("--checkpoint", required=True, help="Path to wound type checkpoint.")
    parser.add_argument("--input", required=True, help="Image or folder.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    input_path = Path(args.input)
    files = [input_path] if input_path.is_file() else sorted(
        p for p in input_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    )
    assist = TorchNeuralAssist(wound_type_model_path=args.checkpoint)
    rows = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        result = assist.predict_wound_type(image)
        if result:
            row = {"image": str(path), **result}
            rows.append(row)
            print(
                f"{path.name}: tipo={result['tipo_provavel_ferida']} "
                f"confidence={result['confidence']:.4f} status={result.get('status', 'assistivo')}"
            )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"predictions": rows}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
