"""Dense pixel-level depth: fuse a high-detail monocular depth model with (multi-sweep) LiDAR.

The monocular model gives sharp relative depth at every pixel (edges, poles, signs, branches) but no
metric scale; LiDAR gives exact metric depth at sparse points. Per image:
  1. robust affine fit in inverse depth: 1/z_lidar ~ a * disp_mono + b   (IRLS with Huber weights)
  2. local correction: residuals at LiDAR pixels spread over the image by push-pull interpolation
  3. depth = 1 / (a * disp + b + residual_field)
Model: Depth Anything V2 (relative) from Hugging Face. Large = CC-BY-NC (non-commercial), Small = Apache-2.0.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def push_pull(val: torch.Tensor, w: torch.Tensor, levels: int = 8) -> torch.Tensor:
    """Fill a sparse field: val/w B x 1 x H x W (w = 0 where unknown) -> dense B x 1 x H x W."""
    pyr = [(val * w, w)]
    x, ww = val * w, w
    for _ in range(levels):
        x, ww = F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(ww, 2, ceil_mode=True)
        pyr.append((x, ww))
    col = pyr[-1][0] / pyr[-1][1].clamp(min=1e-8)
    for x, ww in reversed(pyr[:-1]):
        up = F.interpolate(col, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = (ww * 4).clamp(max=1)
        col = (x / ww.clamp(min=1e-8)) * a + up * (1 - a)
    return col


def _cache_path(model: str, long_side: int, x: torch.Tensor, size: tuple[int, int]):
    """Disk cache for the depth model (set RV_DEPTH_CACHE=<dir>): key = model + input pixels + output size."""
    import hashlib
    import os
    from pathlib import Path

    root = os.environ.get("RV_DEPTH_CACHE")
    if not root:
        return None
    h = hashlib.sha1(f"{model}|{long_side}|{tuple(x.shape)}|{size}".encode())
    h.update(x[:, :, ::4, ::4].contiguous().cpu().numpy().tobytes())  # subsampled pixels: cheap, collision-safe enough
    d = Path(root).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h.hexdigest()}.npy"


class MonoDepthFusion:
    def __init__(self, device: torch.device, model: str = "depth-anything/Depth-Anything-V2-Large-hf",
                 long_side: int = 1036):
        from transformers import AutoModelForDepthEstimation

        self.dev = device
        self.net = AutoModelForDepthEstimation.from_pretrained(model, dtype=torch.float16).to(device).eval()
        self.long_side = long_side
        self.model_name = model

    @torch.inference_mode()
    def relative_disparity(self, images: torch.Tensor) -> torch.Tensor:
        """images B x 3 x H x W (0..1, same size) -> relative disparity B x H x W (larger = nearer)."""
        B, _, H, W = images.shape
        s = self.long_side / max(H, W)
        h, w = int(round(H * s / 14)) * 14, int(round(W * s / 14)) * 14
        x = F.interpolate(images, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - MEAN.to(x.device)) / STD.to(x.device)).half()
        cache = _cache_path(self.model_name, self.long_side, x, (H, W))
        if cache is not None and cache.exists():  # same frames, same model -> same output (fast iteration)
            return torch.from_numpy(np.load(cache)).to(images.device).float()
        disp = self.net(pixel_values=x).predicted_depth.float()
        out = F.interpolate(disp[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        if cache is not None:
            np.save(cache, out.half().cpu().numpy())
        return out

    @staticmethod
    def fuse(disp: torch.Tensor, lidar: torch.Tensor, valid_region: torch.Tensor | None = None,
             iters: int = 5) -> torch.Tensor:
        """disp B x H x W relative disparity, lidar B x H x W metric depth (0 = none) -> dense metric depth."""
        out = []
        for d, z in zip(disp, lidar):
            m = z > 0.5
            if int(m.sum()) < 200:
                out.append(torch.zeros_like(d))
                continue
            x, y = d[m], 1.0 / z[m]
            wts = torch.ones_like(x)
            a, b = torch.tensor(1.0, device=d.device), torch.tensor(0.0, device=d.device)
            for _ in range(iters):  # IRLS (Huber) for a robust affine fit in inverse depth
                A = torch.stack([x * wts, wts], 1)
                sol = torch.linalg.lstsq(A, (y * wts)[:, None]).solution[:, 0]
                a, b = sol[0], sol[1]
                r = (a * x + b - y).abs()
                delta = r.median() * 1.5 + 1e-6
                wts = torch.where(r < delta, torch.ones_like(r), delta / r)
            base = a * d + b
            res = torch.zeros_like(d)
            res[m] = y - base[m]
            # low-frequency correction only (on a 1/8 grid): fixes scale drift without imprinting LiDAR rings
            r8 = F.avg_pool2d((res * m)[None, None], 8, ceil_mode=True)
            w8 = F.avg_pool2d(m[None, None].float(), 8, ceil_mode=True)
            field = push_pull(r8 / w8.clamp(min=1e-8), (w8 > 0).float(), levels=6)
            field = F.avg_pool2d(field, 5, 1, 2, count_include_pad=False)
            field = F.interpolate(field, size=d.shape, mode="bilinear", align_corners=False)[0, 0]
            inv = (base + field).clamp(min=1.0 / 300.0)
            depth = 1.0 / inv
            if valid_region is not None:
                depth = torch.where(valid_region, depth, torch.zeros_like(depth))
            out.append(depth)
        return torch.stack(out)
