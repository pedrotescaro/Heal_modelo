import argparse
import subprocess
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roda uma serie temporal HEAL+ para testar epitelizacao com historico."
    )
    parser.add_argument("--images", nargs="+", required=True, help="Imagens em ordem temporal.")
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--output", default=str(project_root / "temporal_test" / "outputs"))
    parser.add_argument("--temporal-dir", default=str(project_root / "temporal_test" / "temporal_data"))
    parser.add_argument("--auto-preset", action="store_true")
    parser.add_argument("--normalize-illumination", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output)
    temporal_dir = Path(args.temporal_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    temporal_dir.mkdir(parents=True, exist_ok=True)

    for idx, image_path in enumerate(args.images):
        step_out = out_root / f"T{idx:02d}"
        cmd = [
            sys.executable,
            "heal_model_standalone.py",
            "--input",
            str(image_path),
            "--output",
            str(step_out),
            "--patient-id",
            args.patient_id,
            "--temporal-dir",
            str(temporal_dir),
        ]
        if args.auto_preset:
            cmd.append("--auto-preset")
        if args.normalize_illumination:
            cmd.append("--normalize-illumination")
        print(" ".join(cmd))
        completed = subprocess.run(cmd, cwd=str(project_root))
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)

    print(f"Historico temporal: {temporal_dir}")


if __name__ == "__main__":
    main()
