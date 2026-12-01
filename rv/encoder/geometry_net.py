"""Photos-only geometry net [B] v1: per-camera metric depth + moving-object mask from a single image.

Frozen DINOv2-S/14 encoder ([A] in the guide) -> DPT-style multi-scale fusion head (trained by us).
Depth is predicted in a canonical camera (focal f_ref) and rescaled by the real focal length, so the model
transfers across cameras (AV2 ring cams, Tesla cams). Input sides must be multiples of 14.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

F_REF = 500.0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class _Fuse(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.r1, self.r2 = _Res(c), _Res(c)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x, skip=None):
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False) + self.r1(skip)
        return self.out(self.r2(x))


class GeometryNet(nn.Module):
    def __init__(self, backbone: str = "facebook/dinov2-small", layers=(3, 6, 9, 12), c: int = 128,
                 unfreeze_last: int = 0, rgb_guidance: bool = False):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(backbone)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.unfreeze_last = unfreeze_last
        for blk in self.backbone.encoder.layer[len(self.backbone.encoder.layer) - unfreeze_last :]:
            for p in blk.parameters():
                p.requires_grad_(True)
        self.backbone.eval()  # no dropout either way
        dim = self.backbone.config.hidden_size
        self.layers = layers
        self.proj = nn.ModuleList([nn.Conv2d(dim, c, 1) for _ in layers])
        self.scale = nn.ModuleList([
            nn.ConvTranspose2d(c, c, 4, stride=4),
            nn.ConvTranspose2d(c, c, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(c, c, 3, stride=2, padding=1),
        ])
        self.fuse = nn.ModuleList([_Fuse(c) for _ in layers])
        self.head = nn.Sequential(
            nn.Conv2d(c, c // 2, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c // 2, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 2, 1),
        )
        self.rgb_guidance = rgb_guidance
        if rgb_guidance:  # full-resolution image branch: sharp depth edges where the image has edges
            self.guide = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
            self.refine = nn.Sequential(nn.Conv2d(32 + 2, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1),
                                        nn.ReLU(), nn.Conv2d(32, 2, 3, padding=1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # no dropout in the (partly) frozen backbone
        return self

    def head_forward(self, feats, image, fx):
        """Shared by forward() and the runtime (which computes features itself in fp16)."""
        H, W = image.shape[-2:]
        f = [s(p(x)) for x, p, s in zip(feats, self.proj, self.scale)]
        y = self.fuse[3](f[3])
        y = self.fuse[2](y, f[2])
        y = self.fuse[1](y, f[1])
        y = self.fuse[0](y, f[0])
        out = F.interpolate(self.head(y), size=(H, W), mode="bilinear", align_corners=False)
        if self.rgb_guidance:
            out = out + self.refine(torch.cat([self.guide(image.float()), out], 1))
        depth = torch.exp(out[:, 0].clamp(-5, 6)) * (fx.view(-1, 1, 1) / F_REF)
        return depth, out[:, 1]

    def features(self, image: torch.Tensor) -> list[torch.Tensor]:
        B, _, H, W = image.shape
        h, w = H // 14, W // 14
        x = (image - self.mean) / self.std
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.unfreeze_last > 0):
            out = self.backbone(pixel_values=x, output_hidden_states=True)
        feats = []
        for i, l in enumerate(self.layers):
            t = out.hidden_states[l][:, 1:]  # drop CLS
            feats.append(t.transpose(1, 2).reshape(B, -1, h, w).float())
        return feats

    def forward(self, image: torch.Tensor, fx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """image B x 3 x H x W in 0..1, fx B (pixels at this resolution) -> depth (m) B x H x W, dyn logit."""
        return self.head_forward(self.features(image), image, fx)
