from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Tuple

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
    return {k: v / max(n, 1) for k, v in totals.items()}


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, int, int]:
    train_base = SegmentationPairDataset(
        args.images,
        args.masks,
        task="roi",
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=True,
        mask_threshold=args.mask_threshold,
    )
    if args.val_images and args.val_masks:
        val_base = SegmentationPairDataset(
            args.val_images,
            args.val_masks,
            task="roi",
            image_size=args.image_size,
            max_samples=args.max_val_samples or None,
            augment=False,
            mask_threshold=args.mask_threshold,
        )
        train_ds = train_base
        val_ds = val_base
    else:
        val_base = SegmentationPairDataset(
            args.images,
            args.masks,
            task="roi",
            image_size=args.image_size,
            max_samples=args.max_samples or None,
            augment=False,
            mask_threshold=args.mask_threshold,
        )
        n_total = len(train_base)
        n_val = max(1, int(round(n_total * args.val_split)))
        n_val = min(n_val, n_total - 1) if n_total > 1 else 1
        generator = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(n_total, generator=generator).tolist()
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        train_ds = Subset(train_base, train_idx)
        val_ds = Subset(val_base, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device == "cuda",
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a WSNet-style global/local ROI segmentation model.")
    parser.add_argument("--images", default="datasets/wseg_dataset/extracted/wseg_dataset/sample")
    parser.add_argument("--masks", default="datasets/wseg_dataset/extracted/wseg_dataset/mask")
    parser.add_argument("--val-images", default="")
    parser.add_argument("--val-masks", default="")
    parser.add_argument("--output", default="neural/experiments/wseg_wsnet_roi")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=192)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", default="", help="Optional checkpoint to warm-start from.")
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.device = device.type

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, n_train, n_val = make_loaders(args)
    model = build_model("wsnet_patch_fusion", out_channels=1, base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    patch_size = args.image_size // 4
    config = {
        "task": "roi",
        "model": "wsnet_patch_fusion",
        "architecture": "global_unet_plus_4x4_shared_patch_unet_plus_1x1_fusion",
        "base": args.base,
        "image_size": args.image_size,
        "patch_size": patch_size,
        "grid_size": 4,
        "out_channels": 1,
        "mask_threshold": args.mask_threshold,
        "train_images": str(Path(args.images)),
        "train_masks": str(Path(args.masks)),
        "clinical_use": "experimental_roi_assist_only",
    }
    history = []
    best_dice = -1.0
    if args.resume:
        resume_path = Path(args.resume)
        ckpt = torch.load(str(resume_path), map_location=device)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        if isinstance(ckpt, dict):
            history = list(ckpt.get("history") or [])
            for row in history:
                val_dice = float(((row.get("val") or {}).get("dice") or -1.0))
                best_dice = max(best_dice, val_dice)
        config["resumed_from"] = str(resume_path)

    with open(out / "training_config_wsnet_roi.json", "w", encoding="utf-8") as f:
        json.dump({**config, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "n_train": n_train, "n_val": n_val}, f, indent=2)

    print(f"device={device.type} model=wsnet_patch_fusion image_size={args.image_size} patch_size={patch_size} train={n_train} val={n_val}")
    start_epoch = len(history) + 1
    for epoch in range(start_epoch, start_epoch + args.epochs):
        tr = run_epoch(model, train_loader, optimizer, device)
        va = run_epoch(model, val_loader, None, device)
        row = {"epoch": epoch, "train": tr, "val": va}
        history.append(row)
        print(
            f"epoch {epoch:03d} "
            f"train_loss={tr['loss']:.4f} train_dice={tr['dice']:.4f} "
            f"val_loss={va['loss']:.4f} val_dice={va['dice']:.4f} val_iou={va['iou']:.4f}"
        )
        ckpt = {"state_dict": model.state_dict(), "config": config, "metrics": va, "history": history}
        torch.save(ckpt, out / "last_wsnet_roi.pt")
        if va["dice"] > best_dice:
            best_dice = va["dice"]
            torch.save(ckpt, out / "best_wsnet_roi.pt")

    with open(out / "training_history_wsnet_roi.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
