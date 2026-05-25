from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neural.data import SegmentationPairDataset
from neural.losses import DiceLoss
from neural.models import build_model


def batch_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    pred = (torch.sigmoid(logits) >= threshold).float()
    target = target.float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = ((2 * inter + 1.0) / (union + 1.0)).mean().item()
    iou = ((inter + 1.0) / ((pred + target - pred * target).sum(dim=(1, 2, 3)) + 1.0)).mean().item()
    return {"dice": dice, "iou": iou}


def run_epoch(model, loader, optimizer, device, train: bool) -> Dict[str, float]:
    model.train(train)
    dice_loss = DiceLoss()
    total_loss = total_dice = total_iou = 0.0
    n = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"].to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        m = batch_metrics(logits.detach(), y.detach())
        bs = x.shape[0]
        total_loss += float(loss.item()) * bs
        total_dice += m["dice"] * bs
        total_iou += m["iou"] * bs
        n += bs
    return {"loss": total_loss / max(n, 1), "dice": total_dice / max(n, 1), "iou": total_iou / max(n, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HEAL+ experimental ROI U-Net.")
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--val-images", default="")
    parser.add_argument("--val-masks", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="unet", choices=["unet", "attention_unet"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train_ds = SegmentationPairDataset(
        args.images, args.masks, task="roi", image_size=args.image_size,
        max_samples=args.max_samples or None, augment=True,
    )
    val_ds = SegmentationPairDataset(
        args.val_images or args.images,
        args.val_masks or args.masks,
        task="roi",
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=False,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(args.model, out_channels=1, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    best = -1.0
    config = {
        "task": "roi",
        "model": args.model,
        "base": args.base,
        "image_size": args.image_size,
        "out_channels": 1,
        "clinical_use": "experimental_roi_assist_only",
    }
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, opt, device, train=True)
        va = run_epoch(model, val_loader, opt, device, train=False)
        row = {"epoch": epoch, "train": tr, "val": va}
        history.append(row)
        print(f"epoch {epoch:03d} train_loss={tr['loss']:.4f} val_dice={va['dice']:.4f} val_iou={va['iou']:.4f}")
        ckpt = {"state_dict": model.state_dict(), "config": config, "metrics": va, "history": history}
        torch.save(ckpt, out / "last_roi.pt")
        if va["dice"] > best:
            best = va["dice"]
            torch.save(ckpt, out / "best_roi.pt")
    with open(out / "training_history_roi.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

