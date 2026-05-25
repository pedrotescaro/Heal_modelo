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

from neural.data import WOUND_TYPE_CLASSES, WoundTypeClassificationDataset, validate_wound_type_dataset
from neural.models import build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batch_metrics(logits: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    pred = torch.argmax(logits, dim=1)
    acc = (pred == target).float().mean().item()
    return {"accuracy": float(acc)}


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> Dict[str, float]:
    train = optimizer is not None
    model.train(train)
    totals = {"loss": 0.0, "accuracy": 0.0}
    n = 0
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        metrics = batch_metrics(logits.detach(), y.detach())
        bs = x.shape[0]
        totals["loss"] += float(loss.item()) * bs
        totals["accuracy"] += metrics["accuracy"] * bs
        n += bs
    return {k: v / max(n, 1) for k, v in totals.items()}


def make_loaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, int, int]:
    train_ds = WoundTypeClassificationDataset(
        args.data,
        manifest_csv=args.manifest or None,
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=True,
    )
    val_ds = WoundTypeClassificationDataset(
        args.data,
        manifest_csv=args.manifest or None,
        image_size=args.image_size,
        max_samples=args.max_samples or None,
        augment=False,
    )
    n_total = len(train_ds)
    n_val = max(1, int(round(n_total * args.val_split)))
    n_val = min(n_val, n_total - 1) if n_total > 1 else 1
    n_train = max(1, n_total - n_val)
    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(n_total, generator=generator).tolist()
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]
    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(val_ds, val_idx)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    return train_loader, val_loader, len(train_subset), len(val_subset)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AZH/UWM probable wound-type classifier.")
    parser.add_argument("--data", default="neural/datasets/raw/azh_wound_type")
    parser.add_argument("--manifest", default="", help="Optional CSV with image,label columns.")
    parser.add_argument("--output", default="neural/experiments/azh_wound_type")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.20)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--validate-only", action="store_true", help="Only validate the AZH/UWM folder or manifest.")
    args = parser.parse_args()

    seed_everything(args.seed)
    validation = validate_wound_type_dataset(args.data, manifest_csv=args.manifest or None)
    if args.validate_only:
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        return
    if not validation["valid"]:
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        raise SystemExit(
            "AZH/UWM wound-type dataset is not ready. "
            "Place images under neural/datasets/raw/azh_wound_type/venous, diabetic, pressure, surgical "
            "or pass --manifest with image,label columns. These labels are only for probable wound type."
        )
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, n_train, n_val = make_loaders(args)

    model = build_model("wound_type_cnn", out_channels=len(WOUND_TYPE_CLASSES), base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    config = {
        "task": "wound_type_classification",
        "model": "wound_type_cnn",
        "base": args.base,
        "image_size": args.image_size,
        "classes": WOUND_TYPE_CLASSES,
        "num_classes": len(WOUND_TYPE_CLASSES),
        "dataset": "AZH/UWM wound type labels",
        "dataset_validation": validation,
        "label_scope": "probable wound type only; not tissue segmentation labels",
        "clinical_use": "assistive_probable_type_only_not_diagnosis",
    }
    with open(out / "training_config_wound_type.json", "w", encoding="utf-8") as f:
        json.dump({**config, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "n_train": n_train, "n_val": n_val}, f, indent=2)

    history = []
    best_acc = -1.0
    print(f"device={device.type} model=wound_type_cnn classes={WOUND_TYPE_CLASSES} train={n_train} val={n_val}")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, device)
        va = run_epoch(model, val_loader, None, device)
        row = {"epoch": epoch, "train": tr, "val": va}
        history.append(row)
        print(f"epoch {epoch:03d} train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.4f} val_acc={va['accuracy']:.4f}")
        ckpt = {"state_dict": model.state_dict(), "config": config, "metrics": va, "history": history}
        torch.save(ckpt, out / "last_wound_type.pt")
        if va["accuracy"] > best_acc:
            best_acc = va["accuracy"]
            torch.save(ckpt, out / "best_wound_type.pt")

    with open(out / "training_history_wound_type.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
