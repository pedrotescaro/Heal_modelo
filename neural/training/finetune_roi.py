from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from neural.data import SegmentationPairDataset
from neural.losses import DiceLoss
from neural.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    pred = (torch.sigmoid(logits) >= threshold).float()
    target = target.float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    pred_sum = pred.sum(dim=(1, 2, 3))
    target_sum = target.sum(dim=(1, 2, 3))
    union = (pred + target - pred * target).sum(dim=(1, 2, 3))
    dice = ((2 * inter + 1.0) / (pred_sum + target_sum + 1.0)).mean().item()
    iou = ((inter + 1.0) / (union + 1.0)).mean().item()
    return {"dice": dice, "iou": iou}


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Dict[str, float]:
    train = optimizer is not None
    model.train(train)
    dice_loss = DiceLoss()
    totals = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0, "dice": 0.0, "iou": 0.0}
    n = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y)
            dl = dice_loss(logits, y)
            loss = bce + dl
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        metrics = batch_metrics(logits.detach(), y.detach())
        bs = x.shape[0]
        totals["loss"] += float(loss.item()) * bs
        totals["bce"] += float(bce.item()) * bs
        totals["dice_loss"] += float(dl.item()) * bs
        totals["dice"] += metrics["dice"] * bs
        totals["iou"] += metrics["iou"] * bs
        n += bs
    return {key: value / max(n, 1) for key, value in totals.items()}


def split_indices(n_total: int, val_split: float, test_split: float, seed: int) -> Tuple[List[int], List[int], List[int]]:
    if n_total < 3:
        indices = list(range(n_total))
        return indices, indices[:1], indices[:1]
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    n_test = max(1, int(round(n_total * max(0.0, test_split)))) if test_split > 0 else 0
    n_val = max(1, int(round(n_total * max(0.0, val_split))))
    if n_test + n_val >= n_total:
        n_test = max(0, min(n_test, n_total // 5))
        n_val = max(1, min(n_val, n_total // 5))
    test_idx = indices[:n_test]
    val_idx = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]
    if not train_idx:
        train_idx = indices
    if not val_idx:
        val_idx = train_idx[:1]
    if not test_idx:
        test_idx = val_idx
    return train_idx, val_idx, test_idx


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    train_base = SegmentationPairDataset(
        args.images,
        args.masks,
        task="roi",
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=True,
        mask_threshold=args.mask_threshold,
    )
    eval_base = SegmentationPairDataset(
        args.images,
        args.masks,
        task="roi",
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=False,
        mask_threshold=args.mask_threshold,
    )
    train_idx, val_idx, test_idx = split_indices(len(train_base), args.val_split, args.test_split, args.seed)
    train_ds = Subset(train_base, train_idx)
    val_ds = Subset(eval_base, val_idx)
    test_ds = Subset(eval_base, test_idx)

    common = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": args.device == "cuda",
    }
    train_loader = DataLoader(train_ds, shuffle=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    counts = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds), "total": len(train_base)}
    return train_loader, val_loader, test_loader, counts


def validate_training_pairs(args: argparse.Namespace, out: Path) -> Dict[str, Any]:
    ds = SegmentationPairDataset(
        args.images,
        args.masks,
        task="roi",
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=False,
        mask_threshold=args.mask_threshold,
    )
    empty = 0
    very_small = 0
    area_ratios = []
    for image_path, mask_path in ds.items:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        binary = mask > int(args.mask_threshold)
        area_ratio = float(np.count_nonzero(binary) / max(binary.size, 1))
        area_ratios.append(area_ratio)
        if area_ratio == 0:
            empty += 1
        elif area_ratio < 0.001:
            very_small += 1
    ratios = np.asarray(area_ratios, dtype=np.float32)
    report = {
        "images": str(Path(args.images)),
        "masks": str(Path(args.masks)),
        "n_pairs": len(ds.items),
        "empty_masks": empty,
        "very_small_masks": very_small,
        "area_ratio_median": float(np.percentile(ratios, 50)) if ratios.size else 0.0,
        "area_ratio_p05": float(np.percentile(ratios, 5)) if ratios.size else 0.0,
        "area_ratio_p95": float(np.percentile(ratios, 95)) if ratios.size else 0.0,
        "resize_interpolation": "nearest_neighbor_for_masks",
    }
    with open(out / "dataset_validation_train_roi.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def write_history(out: Path, history: List[Dict[str, Any]]) -> None:
    with open(out / "training_history_roi_finetune.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    fields = [
        "epoch",
        "train_loss",
        "train_dice",
        "train_iou",
        "val_loss",
        "val_dice",
        "val_iou",
        "best",
    ]
    with open(out / "training_history_roi_finetune.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in history:
            writer.writerow({
                "epoch": row["epoch"],
                "train_loss": row["train"]["loss"],
                "train_dice": row["train"]["dice"],
                "train_iou": row["train"]["iou"],
                "val_loss": row["val"]["loss"],
                "val_dice": row["val"]["dice"],
                "val_iou": row["val"]["iou"],
                "best": row.get("best", False),
            })


def _plot_series(
    canvas: np.ndarray,
    values: List[float],
    *,
    rect: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    label: str,
    vmin: float,
    vmax: float,
) -> None:
    if not values:
        return
    x0, y0, x1, y1 = rect
    denom = max(vmax - vmin, 1e-6)
    pts = []
    for idx, value in enumerate(values):
        x = x0 + int(round(idx / max(len(values) - 1, 1) * (x1 - x0)))
        y = y1 - int(round((float(value) - vmin) / denom * (y1 - y0)))
        pts.append((x, y))
    for a, b in zip(pts, pts[1:]):
        cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, label, (x0 + 10, y0 + 24 + 24 * (_plot_series.label_row % 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    _plot_series.label_row += 1


_plot_series.label_row = 0  # type: ignore[attr-defined]


def save_curves(out: Path, history: List[Dict[str, Any]]) -> None:
    canvas = np.full((620, 980, 3), 250, dtype=np.uint8)
    cv2.putText(canvas, "ROI fine-tuning curves", (28, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 30, 30), 2, cv2.LINE_AA)
    loss_rect = (60, 90, 455, 550)
    metric_rect = (555, 90, 930, 550)
    for rect, title in [(loss_rect, "loss"), (metric_rect, "dice / iou")]:
        x0, y0, x1, y1 = rect
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)
        cv2.putText(canvas, title, (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2, cv2.LINE_AA)
    losses = [row["train"]["loss"] for row in history] + [row["val"]["loss"] for row in history]
    loss_min = float(min(losses)) if losses else 0.0
    loss_max = float(max(losses)) if losses else 1.0
    _plot_series.label_row = 0  # type: ignore[attr-defined]
    _plot_series(canvas, [row["train"]["loss"] for row in history], rect=loss_rect, color=(60, 120, 220), label="train loss", vmin=loss_min, vmax=loss_max)
    _plot_series(canvas, [row["val"]["loss"] for row in history], rect=loss_rect, color=(200, 90, 70), label="val loss", vmin=loss_min, vmax=loss_max)
    _plot_series.label_row = 0  # type: ignore[attr-defined]
    _plot_series(canvas, [row["train"]["dice"] for row in history], rect=metric_rect, color=(50, 150, 80), label="train dice", vmin=0.0, vmax=1.0)
    _plot_series(canvas, [row["val"]["dice"] for row in history], rect=metric_rect, color=(180, 80, 170), label="val dice", vmin=0.0, vmax=1.0)
    _plot_series(canvas, [row["train"]["iou"] for row in history], rect=metric_rect, color=(60, 170, 190), label="train iou", vmin=0.0, vmax=1.0)
    _plot_series(canvas, [row["val"]["iou"] for row in history], rect=metric_rect, color=(90, 90, 210), label="val iou", vmin=0.0, vmax=1.0)
    cv2.imwrite(str(out / "training_curves_roi_finetune.png"), canvas)


def load_checkpoint_state(path: Path, device: torch.device) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt
    return {"state_dict": ckpt, "config": {}, "metrics": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune HEAL+ ROI segmentation checkpoints on WSEG/FUSeg-style masks.")
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--model", default="wsnet_patch_fusion", choices=["wsnet_patch_fusion", "wseg_wsnet", "wsnet", "unet", "unet_baseline"])
    parser.add_argument("--resume", default="", help="Warm-start from an existing ROI checkpoint.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.10)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.device = device.type

    out = Path(args.output) if args.output else Path("neural") / "experiments" / f"roi_finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, test_loader, counts = make_loaders(args)
    dataset_report = validate_training_pairs(args, out)

    model = build_model(args.model, out_channels=1, base=args.base).to(device)
    if args.resume:
        ckpt = load_checkpoint_state(Path(args.resume), device)
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"resumed_from={args.resume} missing={len(missing)} unexpected={len(unexpected)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    config = {
        "task": "roi_finetune",
        "model": args.model,
        "base": args.base,
        "image_size": args.image_size,
        "mask_threshold": args.mask_threshold,
        "train_images": str(Path(args.images)),
        "train_masks": str(Path(args.masks)),
        "resume": args.resume,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "seed": args.seed,
        "counts": counts,
        "dataset_validation": dataset_report,
        "clinical_use": "experimental_roi_assist_only",
    }
    with open(out / "training_config_roi_finetune.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(
        f"device={device.type} model={args.model} image_size={args.image_size} "
        f"train={counts['train']} val={counts['val']} test={counts['test']} output={out}"
    )
    history: List[Dict[str, Any]] = []
    best_dice = -1.0
    stale_epochs = 0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device)
        va = run_epoch(model, val_loader, None, device)
        improved = va["dice"] > best_dice + args.min_delta
        row = {"epoch": epoch, "train": tr, "val": va, "best": bool(improved)}
        history.append(row)
        ckpt = {"state_dict": model.state_dict(), "config": config, "metrics": va, "history": history}
        torch.save(ckpt, out / "last_roi_finetuned.pt")
        if improved:
            best_dice = va["dice"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(ckpt, out / "best_roi_finetuned.pt")
        else:
            stale_epochs += 1
        write_history(out, history)
        save_curves(out, history)
        print(
            f"epoch {epoch:03d} train_loss={tr['loss']:.4f} train_dice={tr['dice']:.4f} "
            f"val_loss={va['loss']:.4f} val_dice={va['dice']:.4f} val_iou={va['iou']:.4f} "
            f"best_epoch={best_epoch}"
        )
        if args.patience > 0 and stale_epochs >= args.patience:
            print(f"early_stopping epoch={epoch} patience={args.patience}")
            break

    best_path = out / "best_roi_finetuned.pt"
    if best_path.exists():
        best_ckpt = load_checkpoint_state(best_path, device)
        model.load_state_dict(best_ckpt["state_dict"], strict=False)
    test_metrics = run_epoch(model, test_loader, None, device)
    final_report = {
        "best_epoch": best_epoch,
        "best_val_dice": best_dice,
        "test": test_metrics,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(out / "last_roi_finetuned.pt"),
        "history_json": str(out / "training_history_roi_finetune.json"),
        "history_csv": str(out / "training_history_roi_finetune.csv"),
        "curves_png": str(out / "training_curves_roi_finetune.png"),
    }
    with open(out / "training_summary_roi_finetune.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
