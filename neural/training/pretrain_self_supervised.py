from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neural.data import ImageFolderDataset
from neural.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-supervised denoising pretraining for HEAL+ wound images.")
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    ds = ImageFolderDataset(args.images, image_size=args.image_size, max_samples=args.max_samples or None, augment=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = build_model("denoising_autoencoder", out_channels=3, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    config = {
        "task": "self_supervised_autoencoder",
        "model": "denoising_autoencoder",
        "base": args.base,
        "image_size": args.image_size,
        "clinical_use": "feature_pretraining_only",
    }
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for batch in loader:
            x = batch["image"].to(device)
            y = batch["target"].to(device)
            recon = model(x)
            loss = F.mse_loss(recon, y) + 0.15 * F.l1_loss(recon, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * x.shape[0]
            n += x.shape[0]
        row = {"epoch": epoch, "loss": total / max(n, 1)}
        history.append(row)
        print(f"epoch {epoch:03d} reconstruction_loss={row['loss']:.5f}")
        torch.save({"state_dict": model.state_dict(), "config": config, "history": history}, out / "last_self_supervised.pt")
    with open(out / "training_history_self_supervised.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()

