# -*- coding: utf-8 -*-
"""
HEAL+ Neural — Treina com 3 datasets e gera comparison matrix.

Datasets:
  1. CO2Wounds-V2  (ROI binário, 485 train + 122 val)
  2. FUSeg/UWM     (ROI binário, 831 train + 278 test)
  3. WoundTissue   (tecido semântico, 13 imagens)

Fluxo:
  1. Cria diretório combinado (symlinks) CO2 + FUSeg para ROI
  2. Treina ROI U-Net no dataset combinado
  3. Treina Tissue Proposal no WoundTissue + heal_pseudo
  4. Roda inferência nas imagens de teste
  5. Gera neural_experimental_comparison_matrix.png
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset

from neural.data import SegmentationPairDataset, TISSUE_CLASSES
from neural.losses import DiceLoss, FocalLoss, MulticlassDiceLoss
from neural.models import build_model
from neural.inference.runtime import TorchNeuralAssist, tissue_argmax_to_bgr, draw_neural_overlay

# ── Paths ──
CO2_TRAIN_IMGS = PROJECT_ROOT / "neural/datasets/raw/co2wounds_v2/split/train"
CO2_TRAIN_MASKS = PROJECT_ROOT / "neural/datasets/raw/co2wounds_v2/split/train_anns"
CO2_VAL_IMGS = PROJECT_ROOT / "neural/datasets/raw/co2wounds_v2/split/val"
CO2_VAL_MASKS = PROJECT_ROOT / "neural/datasets/raw/co2wounds_v2/split/val_anns"
FUSEG_TRAIN_IMGS = PROJECT_ROOT / "neural/datasets/raw/fuseg_uwm/data/wound_dataset/train/images"
FUSEG_TRAIN_MASKS = PROJECT_ROOT / "neural/datasets/raw/fuseg_uwm/data/wound_dataset/train/labels"
FUSEG_TEST_IMGS = PROJECT_ROOT / "neural/datasets/raw/fuseg_uwm/data/wound_dataset/test/images"
FUSEG_TEST_MASKS = PROJECT_ROOT / "neural/datasets/raw/fuseg_uwm/data/wound_dataset/test/labels"
WT_IMGS = PROJECT_ROOT / "neural/datasets/raw/wound_tissue/image"
WT_MASKS = PROJECT_ROOT / "neural/datasets/raw/wound_tissue/label"
PSEUDO_IMGS = PROJECT_ROOT / "neural/datasets/processed/heal_pseudo/images"
PSEUDO_MASKS = PROJECT_ROOT / "neural/datasets/processed/heal_pseudo/masks"
TEST_ORIGINALS = PROJECT_ROOT / "outputs"


# ═══════════════════════════════════════════════════════════════
# 1. ROI Training (CO2Wounds + FUSeg combined)
# ═══════════════════════════════════════════════════════════════

def roi_batch_metrics(logits, target, threshold=0.5):
    pred = (torch.sigmoid(logits) >= threshold).float()
    target = target.float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = ((2 * inter + 1.0) / (union + 1.0)).mean().item()
    iou_denom = (pred + target - pred * target).sum(dim=(1, 2, 3))
    iou = ((inter + 1.0) / (iou_denom + 1.0)).mean().item()
    return {"dice": dice, "iou": iou}


def train_roi_combined(output_dir: Path, epochs: int, batch_size: int, image_size: int, lr: float, max_samples: int):
    print("\n" + "=" * 60)
    print("  PHASE 1: ROI Training (CO2Wounds-V2 + FUSeg combined)")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build combined dataset
    datasets_train = []
    datasets_val = []
    ms = max_samples or None

    if CO2_TRAIN_IMGS.exists() and CO2_TRAIN_MASKS.exists():
        ds = SegmentationPairDataset(CO2_TRAIN_IMGS, CO2_TRAIN_MASKS, task="roi", image_size=image_size, max_samples=ms, augment=True)
        datasets_train.append(ds)
        print(f"  CO2Wounds train: {len(ds)} pairs")
    if CO2_VAL_IMGS.exists() and CO2_VAL_MASKS.exists():
        ds = SegmentationPairDataset(CO2_VAL_IMGS, CO2_VAL_MASKS, task="roi", image_size=image_size, max_samples=ms, augment=False)
        datasets_val.append(ds)
        print(f"  CO2Wounds val:   {len(ds)} pairs")
    if FUSEG_TRAIN_IMGS.exists() and FUSEG_TRAIN_MASKS.exists():
        ds = SegmentationPairDataset(FUSEG_TRAIN_IMGS, FUSEG_TRAIN_MASKS, task="roi", image_size=image_size, max_samples=ms, augment=True)
        datasets_train.append(ds)
        print(f"  FUSeg train:     {len(ds)} pairs")
    if FUSEG_TEST_IMGS.exists() and FUSEG_TEST_MASKS.exists():
        ds = SegmentationPairDataset(FUSEG_TEST_IMGS, FUSEG_TEST_MASKS, task="roi", image_size=image_size, max_samples=ms, augment=False)
        datasets_val.append(ds)
        print(f"  FUSeg test(val): {len(ds)} pairs")

    if not datasets_train:
        print("  [SKIP] No ROI datasets found.")
        return None

    train_ds = ConcatDataset(datasets_train)
    val_ds = ConcatDataset(datasets_val) if datasets_val else train_ds
    print(f"  Combined train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model("unet", out_channels=1, base=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    dice_loss_fn = DiceLoss()
    history = []
    best_dice = -1.0
    config = {"task": "roi", "model": "unet", "base": 32, "image_size": image_size,
              "out_channels": 1, "datasets": ["co2wounds_v2", "fuseg"],
              "clinical_use": "experimental_roi_assist_only"}

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        t_loss = t_dice = t_n = 0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            m = roi_batch_metrics(logits.detach(), y.detach())
            bs = x.shape[0]
            t_loss += loss.item() * bs
            t_dice += m["dice"] * bs
            t_n += bs
        # Val
        model.eval()
        v_loss = v_dice = v_iou = v_n = 0
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(device)
                y = batch["mask"].to(device)
                logits = model(x)
                loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss_fn(logits, y)
                m = roi_batch_metrics(logits, y)
                bs = x.shape[0]
                v_loss += loss.item() * bs
                v_dice += m["dice"] * bs
                v_iou += m["iou"] * bs
                v_n += bs

        tr = {"loss": t_loss / max(t_n, 1), "dice": t_dice / max(t_n, 1)}
        va = {"loss": v_loss / max(v_n, 1), "dice": v_dice / max(v_n, 1), "iou": v_iou / max(v_n, 1)}
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"  epoch {epoch:03d}  train_loss={tr['loss']:.4f}  val_dice={va['dice']:.4f}  val_iou={va['iou']:.4f}")

        ckpt = {"state_dict": model.state_dict(), "config": config, "metrics": va, "history": history}
        torch.save(ckpt, output_dir / "last_roi.pt")
        if va["dice"] > best_dice:
            best_dice = va["dice"]
            torch.save(ckpt, output_dir / "best_roi.pt")

    with open(output_dir / "training_history_roi.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"  Best ROI Dice: {best_dice:.4f}")
    return output_dir / "best_roi.pt"


# ═══════════════════════════════════════════════════════════════
# 2. Tissue Training (WoundTissue + heal_pseudo)
# ═══════════════════════════════════════════════════════════════

def train_tissue_combined(output_dir: Path, epochs: int, batch_size: int, image_size: int, lr: float, max_samples: int):
    print("\n" + "=" * 60)
    print("  PHASE 2: Tissue Training (WoundTissue + HEAL+ pseudo)")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets_src = []
    if WT_IMGS.exists() and WT_MASKS.exists():
        ds = SegmentationPairDataset(WT_IMGS, WT_MASKS, task="tissue", source="wound_tissue",
                                     image_size=image_size, max_samples=max_samples or None, augment=True)
        datasets_src.append(ds)
        print(f"  WoundTissue:   {len(ds)} pairs")
    if PSEUDO_IMGS.exists() and PSEUDO_MASKS.exists():
        try:
            ds = SegmentationPairDataset(PSEUDO_IMGS, PSEUDO_MASKS, task="tissue", source="heal_pseudo",
                                         image_size=image_size, max_samples=max_samples or None, augment=True)
            datasets_src.append(ds)
            print(f"  HEAL+ pseudo:  {len(ds)} pairs")
        except ValueError:
            print("  [SKIP] No heal_pseudo pairs found.")

    if not datasets_src:
        print("  [SKIP] No tissue datasets found.")
        return None

    source_ds = ConcatDataset(datasets_src)
    print(f"  Combined tissue source: {len(source_ds)}")

    source_loader = DataLoader(source_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    num_classes = len(TISSUE_CLASSES)
    model = build_model("tissue_proposal", out_channels=num_classes, base=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    focal = FocalLoss(ignore_index=255)
    mdice = MulticlassDiceLoss(num_classes=num_classes, ignore_index=255)

    config = {"task": "tissue", "model": "tissue_proposal", "base": 32, "image_size": image_size,
              "num_classes": num_classes, "classes": TISSUE_CLASSES,
              "datasets": ["wound_tissue", "heal_pseudo"],
              "clinical_use": "auxiliary_probability_only_unless_experimental_mode"}
    history = []
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        t_loss = t_n = 0
        for batch in source_loader:
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            logits = model(x)
            loss = focal(logits, y) + mdice(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bs = x.shape[0]
            t_loss += loss.item() * bs
            t_n += bs
        avg_loss = t_loss / max(t_n, 1)
        history.append({"epoch": epoch, "loss": avg_loss})
        print(f"  epoch {epoch:03d}  tissue_loss={avg_loss:.4f}")

        ckpt = {"state_dict": model.state_dict(), "config": config, "history": history}
        torch.save(ckpt, output_dir / "last_tissue_proposal.pt")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ckpt, output_dir / "best_tissue_proposal.pt")

    with open(output_dir / "training_history_tissue.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"  Best tissue loss: {best_loss:.4f}")
    return output_dir / "best_tissue_proposal.pt"


# ═══════════════════════════════════════════════════════════════
# 3. Inference + Comparison Matrix Generation
# ═══════════════════════════════════════════════════════════════

def read_image_cell(path: Path, size: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        img = np.ones((size, size, 3), dtype=np.uint8) * 40
        cv2.putText(img, "N/A", (size // 4, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 2)
        return img
    h, w = img.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.ones((size, size, 3), dtype=np.uint8) * 40
    y = (size - nh) // 2
    x = (size - nw) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def put_label(img, text, xy, scale=0.48, color=(220, 220, 220)):
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def generate_comparison_matrix(
    roi_ckpt: Path | None,
    tissue_ckpt: Path | None,
    output_path: Path,
    test_images: list[Path],
    classic_output_dir: Path,
    cell_size: int = 220,
    comparison_label: str = "3-dataset",
):
    print("\n" + "=" * 60)
    print("  PHASE 3: Generating neural_experimental_comparison_matrix")
    print("=" * 60)

    # Load models
    assist = TorchNeuralAssist(
        roi_model_path=str(roi_ckpt) if roi_ckpt and roi_ckpt.exists() else None,
        tissue_model_path=str(tissue_ckpt) if tissue_ckpt and tissue_ckpt.exists() else None,
    )
    print(f"  Neural assist available: {assist.available}")

    columns = ["original", "classic ROI", "classic tissue_map", "classic overlay",
               "neural/WSNet ROI mask", "neural tissue_map", "neural uncertainty",
               "neural overlay", "summary"]
    n_cols = len(columns)
    n_rows = len(test_images)
    cell = cell_size
    header_h = 44
    footer_h = 28
    bg_color = (35, 35, 35)
    width = n_cols * cell
    height = header_h + n_rows * cell + footer_h
    grid = np.full((height, width, 3), bg_color, dtype=np.uint8)

    # Header
    for ci, title in enumerate(columns):
        x = ci * cell + 8
        put_label(grid, title, (x, 28), 0.42, (200, 200, 200))

    for ri, img_path in enumerate(test_images):
        y0 = header_h + ri * cell
        stem = img_path.stem.replace("_original", "")
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue

        # Col 0: original
        grid[y0:y0 + cell, 0:cell] = read_image_cell(img_path, cell)

        # Col 1: classic ROI
        roi_path = classic_output_dir / f"{stem}_roi_mask.png"
        grid[y0:y0 + cell, cell:2 * cell] = read_image_cell(roi_path, cell)

        # Col 2: classic tissue_map
        tmap_path = classic_output_dir / f"{stem}_classic_tissue_map.png"
        if not tmap_path.exists():
            tmap_path = classic_output_dir / f"{stem}_tissue_map.png"
        grid[y0:y0 + cell, 2 * cell:3 * cell] = read_image_cell(tmap_path, cell)

        # Col 3: classic overlay
        ov_path = classic_output_dir / f"{stem}_classic_overlay.png"
        if not ov_path.exists():
            ov_path = classic_output_dir / f"{stem}_overlay.png"
        if not ov_path.exists():
            ov_path = classic_output_dir / f"{stem}_overlay.jpg"
        grid[y0:y0 + cell, 3 * cell:4 * cell] = read_image_cell(ov_path, cell)

        # Neural predictions
        roi_result = assist.predict_roi(image_bgr) if assist.roi_model else None
        tissue_result = assist.predict_tissue(image_bgr, roi_result["mask"] if roi_result else None) if assist.tissue_model else None

        # Col 4: U-Net ROI mask
        if roi_result is not None:
            roi_vis = np.stack([roi_result["mask"]] * 3, axis=-1)
            roi_vis = cv2.resize(roi_vis, (cell, cell), interpolation=cv2.INTER_NEAREST)
            grid[y0:y0 + cell, 4 * cell:5 * cell] = roi_vis
        else:
            grid[y0:y0 + cell, 4 * cell:5 * cell] = read_image_cell(Path("__none__"), cell)

        # Col 5: neural tissue argmax
        if tissue_result is not None:
            argmax_bgr = tissue_argmax_to_bgr(tissue_result["argmax"])
            argmax_bgr = cv2.resize(argmax_bgr, (cell, cell), interpolation=cv2.INTER_NEAREST)
            grid[y0:y0 + cell, 5 * cell:6 * cell] = argmax_bgr
        else:
            grid[y0:y0 + cell, 5 * cell:6 * cell] = read_image_cell(Path("__none__"), cell)

        # Col 6: neural uncertainty
        if tissue_result is not None:
            unc = np.clip(tissue_result["uncertainty"] * 255, 0, 255).astype(np.uint8)
            unc_bgr = cv2.cvtColor(cv2.resize(unc, (cell, cell)), cv2.COLOR_GRAY2BGR)
            grid[y0:y0 + cell, 6 * cell:7 * cell] = unc_bgr
        else:
            grid[y0:y0 + cell, 6 * cell:7 * cell] = read_image_cell(Path("__none__"), cell)

        # Col 7: neural overlay
        if tissue_result is not None:
            overlay = cv2.resize(tissue_result["overlay"], (cell, cell), interpolation=cv2.INTER_AREA)
            grid[y0:y0 + cell, 7 * cell:8 * cell] = overlay
        else:
            grid[y0:y0 + cell, 7 * cell:8 * cell] = read_image_cell(Path("__none__"), cell)

        # Col 8: summary
        summary = np.full((cell, cell, 3), 45, dtype=np.uint8)
        # Load classic report if available
        report_path = classic_output_dir / f"{stem}_report.json"
        lines = [stem[:22]]
        rep = {}
        if report_path.exists():
            with open(report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
        roi_conf = roi_result["confidence_mean"] if roi_result else 0.0
        tissue_conf = float(tissue_result.get("confidence_mean", 0.0) or 0.0) if tissue_result else 0.0
        tissue_unc = float(tissue_result.get("uncertainty_mean", 0.0) or 0.0) if tissue_result else 0.0
        roi_px = int(np.sum(roi_result["mask"] > 0)) if roi_result else 0
        tissue_pcts = {"gran": 0.0, "esfac": 0.0, "necro": 0.0, "epi": 0.0}
        dominant = "N/A"
        status = "baixa_conf"
        if tissue_result is not None and roi_result is not None and roi_px > 0:
            roi_bool = roi_result["mask"] > 0
            argmax = tissue_result["argmax"]
            cls_map = {2: "gran", 3: "esfac", 4: "necro", 5: "epi"}
            for cls, key in cls_map.items():
                tissue_pcts[key] = float(np.count_nonzero((argmax == cls) & roi_bool) / max(roi_px, 1) * 100.0)
            dominant = max(tissue_pcts, key=tissue_pcts.get)
            if tissue_conf < 0.35 or tissue_unc > 0.75:
                status = "baixa_conf"
            elif tissue_conf >= 0.50 and tissue_unc <= 0.60:
                status = "confiavel"
            else:
                status = "revisar"
        lines.append(f"ROI px: {roi_px}")
        lines.append(f"ROI conf: {roi_conf:.3f}")
        wound_type = rep.get("tipo_provavel_ferida", {}) if isinstance(rep, dict) else {}
        if isinstance(wound_type, dict):
            lines.append(f"tipo: {str(wound_type.get('classe', 'N/A'))[:14]}")
        lines.append(f"pred: {dominant}")
        lines.append(f"gran: {tissue_pcts['gran']:.1f}%")
        lines.append(f"esfac: {tissue_pcts['esfac']:.1f}%")
        lines.append(f"necro: {tissue_pcts['necro']:.1f}%")
        lines.append(f"epi: {tissue_pcts['epi']:.1f}%")
        lines.append(f"inc: {float(rep.get('percentual_incerto', 0.0) or 0.0):.1f}%" if isinstance(rep, dict) else "inc: 0.0%")
        lines.append(f"unc: {tissue_unc:.3f}")
        lines.append(f"status: {status}")
        lines.append(f"mode: {comparison_label[:28]}")
        for li, line in enumerate(lines[:11]):
            put_label(summary, line, (6, 18 + li * 18), 0.34, (200, 200, 200))
        grid[y0:y0 + cell, 8 * cell:9 * cell] = summary

        # Grid lines
        for ci in range(n_cols + 1):
            x = ci * cell
            if x < width:
                cv2.line(grid, (x, y0), (x, y0 + cell), (60, 60, 60), 1)
        cv2.line(grid, (0, y0), (width - 1, y0), (60, 60, 60), 1)

    # Footer
    put_label(grid, f"HEAL+ neural experimental comparison - {comparison_label} - {time.strftime('%Y-%m-%d %H:%M')}",
              (10, height - 8), 0.38, (130, 130, 130))

    cv2.imwrite(str(output_path), grid)
    print(f"  Saved: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="HEAL+ Train 3 datasets + generate comparison matrix.")
    parser.add_argument("--epochs-roi", type=int, default=10, help="ROI training epochs")
    parser.add_argument("--epochs-tissue", type=int, default=15, help="Tissue training epochs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr-roi", type=float, default=1e-3)
    parser.add_argument("--lr-tissue", type=float, default=8e-4)
    parser.add_argument("--max-samples", type=int, default=0, help="Limit samples per dataset (0=all)")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "neural/experiments/3datasets_combined"))
    parser.add_argument("--matrix-output", default=str(PROJECT_ROOT / "outputs/neural_experimental_comparison_matrix.png"))
    parser.add_argument("--cell-size", type=int, default=220)
    parser.add_argument("--comparison-label", default="3-dataset")
    parser.add_argument("--skip-roi", action="store_true", help="Skip ROI training (use existing)")
    parser.add_argument("--skip-tissue", action="store_true", help="Skip tissue training (use existing)")
    args = parser.parse_args()

    out = Path(args.output)
    t0 = time.time()

    # Phase 1: ROI training
    roi_out = out / "roi"
    roi_ckpt = roi_out / "best_roi.pt"
    if args.skip_roi and roi_ckpt.exists():
        print(f"\n  [SKIP] ROI training — using {roi_ckpt}")
    else:
        roi_ckpt = train_roi_combined(roi_out, args.epochs_roi, args.batch_size,
                                       args.image_size, args.lr_roi, args.max_samples)

    # Phase 2: Tissue training
    tissue_out = out / "tissue"
    tissue_ckpt = tissue_out / "best_tissue_proposal.pt"
    if args.skip_tissue and tissue_ckpt.exists():
        print(f"\n  [SKIP] Tissue training — using {tissue_ckpt}")
    else:
        tissue_ckpt = train_tissue_combined(tissue_out, args.epochs_tissue, args.batch_size,
                                             args.image_size, args.lr_tissue, args.max_samples)

    # Phase 3: Gather test images and generate matrix
    test_images = sorted(TEST_ORIGINALS.glob("*_original.jpg"))
    if not test_images:
        print("  [WARN] No *_original.jpg found in outputs/, using WoundTissue images")
        test_images = sorted(WT_IMGS.glob("*.png"))[:4]

    matrix_path = generate_comparison_matrix(
        roi_ckpt=roi_ckpt,
        tissue_ckpt=tissue_ckpt,
        output_path=Path(args.matrix_output),
        test_images=test_images,
        classic_output_dir=TEST_ORIGINALS,
        cell_size=args.cell_size,
        comparison_label=args.comparison_label,
    )

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  DONE in {elapsed:.0f}s")
    print(f"  ROI checkpoint:    {roi_ckpt}")
    print(f"  Tissue checkpoint: {tissue_ckpt}")
    print(f"  Comparison matrix: {matrix_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
