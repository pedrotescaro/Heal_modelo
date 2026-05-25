from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 3, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.blocks = nn.ModuleList()
        prev = in_ch
        for feat in features:
            self.blocks.append(ConvBlock(prev, feat))
            prev = feat
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        skips: List[torch.Tensor] = []
        for block in self.blocks:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        return skips, x


class Decoder(nn.Module):
    def __init__(self, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        rev = list(reversed(features))
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        prev = rev[0] * 2
        for feat in rev:
            self.upconvs.append(nn.ConvTranspose2d(prev, feat, kernel_size=2, stride=2))
            self.blocks.append(ConvBlock(feat * 2, feat))
            prev = feat

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        skips = list(reversed(skips))
        for idx, skip in enumerate(skips):
            x = self.upconvs[idx](x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = self.blocks[idx](x)
        return x


class UNetBaseline(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.encoder = Encoder(in_channels, features)
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        self.decoder = Decoder(features)
        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        skips, pooled = self.encoder(x)
        bottleneck = self.bottleneck(pooled)
        decoded = self.decoder(bottleneck, skips)
        logits = self.head(decoded)
        if return_features:
            return logits, bottleneck
        return logits


class AttentionGate(nn.Module):
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.skip = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(gate, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        attn = F.relu(self.gate(gate) + self.skip(skip), inplace=True)
        return skip * self.psi(attn)


class AttentionUNet(UNetBaseline):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__(in_channels, out_channels, features)
        rev = list(reversed(features))
        self.attn = nn.ModuleList([
            AttentionGate(gate_ch=rev[i] * 2 if i == 0 else rev[i - 1], skip_ch=rev[i], inter_ch=max(8, rev[i] // 2))
            for i in range(len(rev))
        ])

    def forward(self, x: torch.Tensor, return_features: bool = False):
        skips, pooled = self.encoder(x)
        bottleneck = self.bottleneck(pooled)
        decoded_input = bottleneck
        gated_skips = []
        gate = bottleneck
        for idx, skip in enumerate(reversed(skips)):
            gated = self.attn[idx](gate, skip)
            gated_skips.append(gated)
            gate = gated
        decoded = self.decoder(decoded_input, list(reversed(gated_skips)))
        logits = self.head(decoded)
        if return_features:
            return logits, bottleneck
        return logits


class TissueProposalUNet(UNetBaseline):
    """Auxiliary multiclass tissue proposal network.

    Class order:
    0 background, 1 wound_uncertain, 2 granulation, 3 slough,
    4 necrosis, 5 epithelialization.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 6, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__(in_channels, num_classes, features)
        self.num_classes = num_classes


class WSNetPatchFusion(nn.Module):
    """WSNet-style global/local segmentation model.

    The model mirrors the WACV slide architecture: one full-image segmentation
    branch, one shared-weight patch branch, concatenation, then a 1x1 fusion
    convolution.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: Tuple[int, ...] = (32, 64, 128, 256),
        *,
        grid_size: int = 4,
    ):
        super().__init__()
        self.grid_size = int(grid_size)
        self.out_channels = int(out_channels)
        self.global_model = UNetBaseline(in_channels, out_channels, features)
        self.patch_model = UNetBaseline(in_channels, out_channels, features)
        self.fusion = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1)

    def _patch_branch(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        grid = self.grid_size
        if h % grid != 0 or w % grid != 0:
            raise ValueError(f"Input size {(h, w)} must be divisible by grid_size={grid}")
        ph, pw = h // grid, w // grid
        patches = (
            x.reshape(b, c, grid, ph, grid, pw)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .reshape(b * grid * grid, c, ph, pw)
        )
        patch_logits = self.patch_model(patches)
        if patch_logits.shape[-2:] != (ph, pw):
            patch_logits = F.interpolate(patch_logits, size=(ph, pw), mode="bilinear", align_corners=False)
        patch_logits = (
            patch_logits.reshape(b, grid, grid, self.out_channels, ph, pw)
            .permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .reshape(b, self.out_channels, h, w)
        )
        return patch_logits

    def forward(self, x: torch.Tensor, return_features: bool = False):
        global_logits = self.global_model(x)
        if global_logits.shape[-2:] != x.shape[-2:]:
            global_logits = F.interpolate(global_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        patch_logits = self._patch_branch(x)
        logits = self.fusion(torch.cat([global_logits, patch_logits], dim=1))
        if return_features:
            return logits, torch.cat([global_logits, patch_logits], dim=1)
        return logits


class _GradientReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = float(lambd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReverse.apply(x, self.lambd)


class DomainDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 512, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(1)


class DenoisingAutoEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, features: Tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.encoder = Encoder(in_channels, features)
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        self.decoder = Decoder(features)
        self.head = nn.Sequential(nn.Conv2d(features[0], in_channels, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, return_features: bool = False):
        skips, pooled = self.encoder(x)
        bottleneck = self.bottleneck(pooled)
        decoded = self.decoder(bottleneck, skips)
        recon = self.head(decoded)
        if return_features:
            return recon, bottleneck
        return recon


class WoundTypeCNN(nn.Module):
    """Lightweight image classifier for probable wound type.

    The model is intentionally separate from tissue segmentation. Its class
    order is defined by ``neural.data.WOUND_TYPE_CLASSES``.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 4, base: int = 32):
        super().__init__()
        widths = (base, base * 2, base * 4, base * 8)
        layers = []
        prev = in_channels
        for width in widths:
            layers.extend(
                [
                    nn.Conv2d(prev, width, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                ]
            )
            prev = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(widths[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(name: str, *, out_channels: int = 1, in_channels: int = 3, base: int = 32) -> nn.Module:
    features = (base, base * 2, base * 4, base * 8)
    name = name.lower()
    if name in {"unet", "unet_baseline", "roi"}:
        return UNetBaseline(in_channels, out_channels, features)
    if name in {"attention_unet", "att_unet", "attention"}:
        return AttentionUNet(in_channels, out_channels, features)
    if name in {"tissue", "tissue_proposal", "tissue_unet"}:
        return TissueProposalUNet(in_channels, out_channels, features)
    if name in {"wsnet", "wsnet_patch_fusion", "wseg_wsnet"}:
        return WSNetPatchFusion(in_channels, out_channels, features, grid_size=4)
    if name in {"autoencoder", "dae", "denoising_autoencoder"}:
        return DenoisingAutoEncoder(in_channels, features)
    if name in {"wound_type_cnn", "azh_wound_type", "wound_classifier"}:
        return WoundTypeCNN(in_channels, out_channels, base)
    raise ValueError(f"Unknown model: {name}")
