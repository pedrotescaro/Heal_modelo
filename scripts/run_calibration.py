import argparse
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from heal_calibration import (  # noqa: E402
    DEFAULT_CALIBRATION_SWEEPS,
    CalibrationPreset,
    PresetManager,
    calibrate_thresholds,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HEAL+ calibracao orientada por dataset (grid/ROC manual)."
    )
    parser.add_argument("--images", required=True, help="Pasta com imagens anotadas.")
    parser.add_argument("--ground-truth", required=True, help="Pasta com masks GT.")
    parser.add_argument("--preset", default="celular_generico", help="Preset base.")
    parser.add_argument("--presets-dir", default=str(project_root / "presets"))
    parser.add_argument("--output", default=str(project_root / "calibration_results"))
    parser.add_argument("--max-images", type=int, default=10)
    parser.add_argument("--save-best", action="store_true", help="Atualiza o preset com os melhores thresholds.")
    args = parser.parse_args()

    images_dir = Path(args.images)
    gt_dir = Path(args.ground_truth)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    manager = PresetManager(args.presets_dir)
    base_preset = manager.load(args.preset)
    calibrated = CalibrationPreset(**base_preset.to_dict())

    full_report = {
        "base_preset": args.preset,
        "images_dir": str(images_dir),
        "ground_truth_dir": str(gt_dir),
        "max_images": args.max_images,
        "sweeps": [],
    }

    for sweep in DEFAULT_CALIBRATION_SWEEPS:
        print(f"\n=== {sweep['name']} ({sweep['param_name']}) ===")
        results = calibrate_thresholds(
            images_dir=images_dir,
            gt_dir=gt_dir,
            base_preset=calibrated,
            param_name=sweep["param_name"],
            param_range=sweep["param_range"],
            n_steps=sweep["n_steps"],
            target_tissue=sweep["target_tissue"],
            max_images=args.max_images,
        )
        best = max(results, key=lambda row: row.get("dice", 0.0)) if results else None
        if best:
            setattr(calibrated, sweep["param_name"], float(best["threshold_value"]))
            print(
                f"melhor {sweep['param_name']}={best['threshold_value']} "
                f"Dice={best['dice']:.4f} IoU={best['iou']:.4f} "
                f"n={best.get('evaluated_images', 0)}"
            )
        full_report["sweeps"].append({
            "config": sweep,
            "best": best,
            "results": results,
        })

    calibrated.calibrated_on = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    calibrated.calibrated_images = int(args.max_images)
    best_dice_values = [
        item["best"]["dice"]
        for item in full_report["sweeps"]
        if item.get("best")
    ]
    calibrated.mean_dice = float(sum(best_dice_values) / len(best_dice_values)) if best_dice_values else 0.0

    report_path = out_dir / f"calibration_{args.preset}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\nRelatorio salvo: {report_path}")

    if args.save_best:
        manager.save(calibrated)
        print(f"Preset atualizado: {args.preset}")
    else:
        candidate_path = out_dir / f"{args.preset}_candidate.json"
        with open(candidate_path, "w", encoding="utf-8") as f:
            json.dump(calibrated.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Preset candidato salvo: {candidate_path}")


if __name__ == "__main__":
    main()
