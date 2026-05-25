from __future__ import annotations

import argparse
import json
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neural.data import ImageFolderDataset, SegmentationPairDataset, TISSUE_CLASSES, validate_tissue_segmentation_dataset
from neural.losses import FocalLoss, MulticlassDiceLoss, consistency_loss, entropy_minimization_loss
from neural.models import DomainDiscriminator, GradientReversalLayer, build_model


def masked_tissue_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    focal = FocalLoss(ignore_index=255)(logits, target)
    dice = MulticlassDiceLoss(num_classes=len(TISSUE_CLASSES), ignore_index=255)(logits, target)
    return focal + dice


def main() -> None:
    parser = argparse.ArgumentParser(description="Train experimental tissue proposal U-Net with weak labels and adversarial domain adaptation.")
    parser.add_argument("--source-images", required=True)
    parser.add_argument("--source-masks", required=True)
    parser.add_argument("--target-images", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-format", default="heal_pseudo", choices=["heal_pseudo", "wound_tissue", "generic"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--lambda-adv", type=float, default=0.05)
    parser.add_argument("--lambda-consistency", type=float, default=0.1)
    parser.add_argument("--lambda-entropy", type=float, default=0.01)
    parser.add_argument("--validate-only", action="store_true", help="Only validate the tissue image/mask pairs.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tissue_validation = validate_tissue_segmentation_dataset(
        args.source_images,
        args.source_masks,
        source=args.source_format,
    )
    if args.validate_only:
        print(json.dumps(tissue_validation, indent=2, ensure_ascii=False))
        return
    if not tissue_validation["valid"]:
        print(json.dumps(tissue_validation, indent=2, ensure_ascii=False))
        raise SystemExit("Tissue dataset is not ready for training.")
    source_ds = SegmentationPairDataset(
        args.source_images, args.source_masks, task="tissue", source=args.source_format,
        image_size=args.image_size, max_samples=args.max_samples or None, augment=True,
    )
    source_loader = DataLoader(source_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    target_loader = None
    if args.target_images:
        target_ds = ImageFolderDataset(args.target_images, image_size=args.image_size, max_samples=args.max_samples or None, augment=True)
        target_loader = DataLoader(target_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = build_model("tissue_proposal", out_channels=len(TISSUE_CLASSES), base=args.base).to(device)
    grl = GradientReversalLayer(1.0)
    discriminator = DomainDiscriminator(in_channels=args.base * 16).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(discriminator.parameters()), lr=args.lr, weight_decay=1e-4)
    history = []
    config = {
        "task": "tissue",
        "model": "tissue_proposal",
        "base": args.base,
        "image_size": args.image_size,
        "num_classes": len(TISSUE_CLASSES),
        "classes": TISSUE_CLASSES,
        "domain_adaptation_used": bool(target_loader is not None),
        "pseudo_label_source": args.source_format,
        "dataset_validation": tissue_validation,
        "label_scope": tissue_validation.get("label_scope"),
        "pseudo_labels_are_ground_truth": False,
        "clinical_use": "auxiliary_probability_only_unless_experimental_mode",
    }
    best = 10**9
    for epoch in range(1, args.epochs + 1):
        model.train()
        discriminator.train()
        totals = {"loss": 0.0, "supervised": 0.0, "adv": 0.0, "consistency": 0.0, "entropy": 0.0}
        n = 0
        target_iter = cycle(target_loader) if target_loader is not None else None
        for source_batch in source_loader:
            xs = source_batch["image"].to(device)
            ys = source_batch["mask"].to(device)
            logits_s, feat_s = model(xs, return_features=True)
            sup = masked_tissue_loss(logits_s, ys)
            adv = torch.tensor(0.0, device=device)
            cons = torch.tensor(0.0, device=device)
            ent = torch.tensor(0.0, device=device)
            if target_iter is not None:
                target_batch = next(target_iter)
                xt = target_batch["image"].to(device)
                logits_t, feat_t = model(xt, return_features=True)
                ds = discriminator(grl(feat_s))
                dt = discriminator(grl(feat_t))
                adv = F.binary_cross_entropy_with_logits(ds, torch.zeros_like(ds)) + F.binary_cross_entropy_with_logits(dt, torch.ones_like(dt))
                xt_aug = torch.clamp(xt + torch.randn_like(xt) * 0.025, 0, 1)
                logits_t_aug = model(xt_aug)
                cons = consistency_loss(logits_t, logits_t_aug)
                wound_like = torch.argmax(logits_t.detach(), dim=1) > 0
                ent = entropy_minimization_loss(logits_t, wound_like)
            loss = sup + args.lambda_adv * adv + args.lambda_consistency * cons + args.lambda_entropy * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bs = xs.shape[0]
            totals["loss"] += float(loss.item()) * bs
            totals["supervised"] += float(sup.item()) * bs
            totals["adv"] += float(adv.item()) * bs
            totals["consistency"] += float(cons.item()) * bs
            totals["entropy"] += float(ent.item()) * bs
            n += bs
        row = {"epoch": epoch, **{k: v / max(n, 1) for k, v in totals.items()}}
        history.append(row)
        print(f"epoch {epoch:03d} loss={row['loss']:.4f} sup={row['supervised']:.4f} adv={row['adv']:.4f}")
        ckpt = {"state_dict": model.state_dict(), "config": config, "history": history}
        torch.save(ckpt, out / "last_tissue_proposal.pt")
        if row["loss"] < best:
            best = row["loss"]
            torch.save(ckpt, out / "best_tissue_proposal.pt")
    with open(out / "training_history_tissue_adversarial.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
