import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path, size: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        img = np.ones((size, size, 3), dtype=np.uint8) * 245
        cv2.putText(img, "N/A", (size // 3, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2)
        return img
    h, w = img.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.ones((size, size, 3), dtype=np.uint8) * 250
    y = (size - nh) // 2
    x = (size - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def put_label(img: np.ndarray, text: str, xy: tuple[int, int], scale: float = 0.48, color=(30, 30, 30)) -> None:
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def find_stems(input_dir: Path) -> list[str]:
    stems = []
    for report in sorted(input_dir.glob("*_report.json")):
        stem = report.stem.replace("_report", "")
        if (input_dir / f"{stem}_original.jpg").exists():
            stems.append(stem)
    return stems


def main() -> None:
    parser = argparse.ArgumentParser(description="Cria matriz visual para docs do HEAL+.")
    parser.add_argument("--input", default="outputs", help="Pasta com outputs do HEAL+.")
    parser.add_argument("--output", default="outputs/docs_tissue_comparison_matrix.png")
    parser.add_argument("--cell-size", type=int, default=180)
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stems = find_stems(input_dir)
    if not stems:
        raise SystemExit(f"Nenhum *_report.json encontrado em {input_dir}")

    columns = ["Original", "Overlay limpo", "Mapa tecidos", "Incerteza", "Resumo"]
    cell = int(args.cell_size)
    header_h = 54
    row_label_w = 168
    footer_h = 18
    rows = len(stems)
    width = row_label_w + len(columns) * cell
    height = header_h + rows * cell + footer_h
    grid = np.ones((height, width, 3), dtype=np.uint8) * 255

    for col_idx, title in enumerate(columns):
        x = row_label_w + col_idx * cell + 10
        put_label(grid, title, (x, 32), 0.55, (20, 20, 20))

    tissue_colors = {
        "gran": (60, 60, 220),
        "necro": (30, 30, 60),
        "esfac": (80, 220, 220),
        "epi": (200, 180, 255),
    }

    for row_idx, stem in enumerate(stems):
        y0 = header_h + row_idx * cell
        put_label(grid, stem, (10, y0 + 28), 0.48, (20, 20, 20))

        report_path = input_dir / f"{stem}_report.json"
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        image_paths = [
            input_dir / f"{stem}_original.jpg",
            input_dir / f"{stem}_overlay_sem_minimapa.png",
            input_dir / f"{stem}_tissue_map.png",
            input_dir / f"{stem}_uncertainty.png",
        ]
        if not image_paths[1].exists():
            image_paths[1] = input_dir / f"{stem}_overlay.png"

        for col_idx, path in enumerate(image_paths):
            x0 = row_label_w + col_idx * cell
            tile = read_image(path, cell - 12)
            grid[y0 + 6:y0 + cell - 6, x0 + 6:x0 + cell - 6] = tile
            cv2.rectangle(grid, (x0, y0), (x0 + cell, y0 + cell), (215, 215, 215), 1)

        x_summary = row_label_w + 4 * cell
        summary = np.ones((cell, cell, 3), dtype=np.uint8) * 248
        lines = [
            f"Pred: {str(report.get('tecido_predominante', 'N/A'))[:20]}",
            f"Gran: {float(report.get('percentual_granulacao', 0.0)):.1f}%",
            f"Necro: {float(report.get('percentual_necrose', 0.0)):.1f}%",
            f"Esfac: {float(report.get('percentual_esfacelo', 0.0)):.1f}%",
            f"Epi: {float(report.get('percentual_epitelizacao', 0.0)):.1f}%",
            f"N/C: {float(report.get('percentual_nao_classificado', 0.0)):.1f}%",
        ]
        for idx, line in enumerate(lines):
            color = (45, 45, 45)
            for key, tissue_color in tissue_colors.items():
                if line.lower().startswith(key):
                    color = tissue_color
            put_label(summary, line, (10, 24 + idx * 24), 0.45, color)
        cv2.rectangle(summary, (0, 0), (cell - 1, cell - 1), (215, 215, 215), 1)
        grid[y0:y0 + cell, x_summary:x_summary + cell] = summary

    put_label(grid, "HEAL+ comparacao qualitativa de processamento e tecidos", (10, height - 6), 0.42, (90, 90, 90))
    cv2.imwrite(str(output_path), grid)
    print(output_path)


if __name__ == "__main__":
    main()
