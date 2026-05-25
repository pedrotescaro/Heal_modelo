from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def find_original_for_tissue_map(tissue_map: Path) -> Path | None:
    stem = tissue_map.stem.removesuffix("_tissue_map")
    candidates = [
        tissue_map.with_name(f"{stem}_original.jpg"),
        tissue_map.with_name(f"{stem}_original.png"),
        tissue_map.with_name(f"{stem}.jpg"),
        tissue_map.with_name(f"{stem}.png"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weak tissue pseudo-label pairs from HEAL+ output folders.")
    parser.add_argument("--heal-output", required=True, help="Folder containing *_original and *_tissue_map files.")
    parser.add_argument("--output", required=True, help="Destination folder with images/ and masks/.")
    args = parser.parse_args()
    src = Path(args.heal_output)
    out = Path(args.output)
    images = out / "images"
    masks = out / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    count = 0
    for tm in sorted(src.rglob("*_tissue_map.png")):
        original = find_original_for_tissue_map(tm)
        if original is None:
            continue
        stem = tm.stem.removesuffix("_tissue_map")
        prefix = tm.parent.relative_to(src).as_posix().replace("/", "__").replace(" ", "_")
        unique_stem = f"{prefix}__{stem}" if prefix not in {"", "."} else stem
        img_dest = images / f"{unique_stem}{original.suffix.lower()}"
        mask_dest = masks / f"{unique_stem}.png"
        shutil.copy2(original, img_dest)
        shutil.copy2(tm, mask_dest)
        count += 1
    print(f"pseudo-label pairs: {count}")


if __name__ == "__main__":
    main()
