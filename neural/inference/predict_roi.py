from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from neural.inference.runtime import TorchNeuralAssist, save_prediction_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict wound ROI with an experimental PyTorch U-Net.")
    parser.add_argument("--checkpoint", required=True, help="Path to ROI checkpoint.")
    parser.add_argument("--input", required=True, help="Image or folder.")
    parser.add_argument("--output", required=True, help="Output folder.")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [input_path] if input_path.is_file() else sorted(
        p for p in input_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    )
    assist = TorchNeuralAssist(roi_model_path=args.checkpoint, threshold=args.threshold)
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        result = assist.predict_roi(image)
        if result:
            save_prediction_bundle(output_dir, path.stem, result, prefix="unet_roi")
            print(f"{path.name}: confidence={result['confidence_mean']:.4f}")


if __name__ == "__main__":
    main()

