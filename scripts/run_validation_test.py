import argparse
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(project_root))
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roda predicoes HEAL+ e avaliacao Dice/IoU/ROI."
    )
    parser.add_argument("--images", required=True, help="Pasta ou imagem de entrada.")
    parser.add_argument("--ground-truth", required=True, help="Pasta com masks GT.")
    parser.add_argument("--output", default=str(project_root / "eval_sample"))
    parser.add_argument("--preset", default="")
    parser.add_argument("--auto-preset", action="store_true")
    parser.add_argument("--normalize-illumination", action="store_true")
    parser.add_argument("--unet-onnx", default="", help="Modelo U-Net ONNX para comparar ROI assistida.")
    args = parser.parse_args()

    out_dir = Path(args.output)
    cv_dir = out_dir / "predictions_cv"
    unet_dir = out_dir / "predictions_unet"
    results_dir = out_dir / "results"
    cv_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    base_cmd = [
        sys.executable,
        "heal_model_standalone.py",
        "--input",
        str(args.images),
    ]
    if args.preset:
        base_cmd += ["--preset", args.preset]
    if args.auto_preset:
        base_cmd += ["--auto-preset"]
    if args.normalize_illumination:
        base_cmd += ["--normalize-illumination"]

    run(base_cmd + ["--output", str(cv_dir)])
    run([
        sys.executable,
        "heal_evaluation.py",
        "--predictions",
        str(cv_dir),
        "--ground-truth",
        str(args.ground_truth),
        "--output",
        str(results_dir),
        "--version",
        "cv",
    ])

    if args.unet_onnx:
        unet_dir.mkdir(parents=True, exist_ok=True)
        run(
            base_cmd
            + [
                "--output",
                str(unet_dir),
                "--roi-assist-unet",
                "--unet-onnx",
                str(args.unet_onnx),
            ]
        )
        run([
            sys.executable,
            "heal_evaluation.py",
            "--ground-truth",
            str(args.ground_truth),
            "--output",
            str(results_dir),
            "--compare",
            f"cv={cv_dir}",
            f"unet={unet_dir}",
        ])


if __name__ == "__main__":
    main()
