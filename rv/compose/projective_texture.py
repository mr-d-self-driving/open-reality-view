"""Projective texturing: re-colour the chase-cam render from the real cameras' full-resolution photos.

For each rendered pixel: back-project with the rendered depth to a world point, project it into every
real camera, keep cameras that actually see that point (depth test against the map rendered from that
camera, shadow-map style, conservative at edges, ego body masked), and blend their colours weighted by
viewing-direction similarity. Pixels no camera sees keep the splat colour. One Metal thread per pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

_SRC = r"""
#include <metal_stdlib>
using namespace metal;

// prm: [0..3] K_v (fx, fy, cx, cy), [4..15] T_wc_v (3x4 row-major), [16] W, [17] H, [18] C, [19] stride,
//      [20] GH, [21] GW, [22] sharpness, [23] ground_z
// cam (24 floats each): [0..11] T_cw (3x4), [12..15] K (fx, fy, cx, cy), [16..18] centre, [19] Wc, [20] Hc
kernel void retexture(device float* out [[buffer(0)]],
                      device const float* rgb [[buffer(1)]],
                      device const float* depth [[buffer(2)]],
                      device const float* alpha [[buffer(3)]],
                      device const float* prm [[buffer(4)]],
                      device const float* cam [[buffer(5)]],
                      device const int* off [[buffer(6)]],
                      device const uchar* img [[buffer(7)]],
                      device const float* vdep [[buffer(8)]],
                      device float* sky_out [[buffer(9)]],
                      device float* obs_out [[buffer(10)]],
                      uint i [[thread_position_in_grid]]) {
    int W = int(prm[16]), H = int(prm[17]), C = int(prm[18]);
    if (i >= uint(W * H)) return;
    out[i * 3] = rgb[i * 3]; out[i * 3 + 1] = rgb[i * 3 + 1]; out[i * 3 + 2] = rgb[i * 3 + 2];
    sky_out[i] = 0.0f;
    obs_out[i] = 0.0f;
    float d = depth[i];
    float px = float(i % uint(W)) + 0.5f, py = float(i / uint(W)) + 0.5f;
    int stride_s = int(prm[19]), GH_s = int(prm[20]), GW_s = int(prm[21]);
    if (!(d < 1e8f) || alpha[i] < 0.3f) {
        // sky dome: no geometry here -> take the real sky from the photos (direction only, at infinity),
        // only from cameras that see no geometry in that direction and only sky-coloured samples
        float3 rc = float3((px - prm[2]) / prm[0], (py - prm[3]) / prm[1], 1.0f);
        float3 dir = normalize(float3(prm[4] * rc.x + prm[5] * rc.y + prm[6] * rc.z,
                                      prm[8] * rc.x + prm[9] * rc.y + prm[10] * rc.z,
                                      prm[12] * rc.x + prm[13] * rc.y + prm[14] * rc.z));
        if (dir.z < 0.03f) return;
        float3 Ps = float3(prm[7], prm[11], prm[15]) + dir * 3000.0f;
        float3 sacc = float3(0.0f);
        float sw = 0.0f;
        for (int c = 0; c < C; ++c) {
            device const float* k = cam + c * 24;
            float3 q = float3(k[0] * Ps.x + k[1] * Ps.y + k[2] * Ps.z + k[3],
                              k[4] * Ps.x + k[5] * Ps.y + k[6] * Ps.z + k[7],
                              k[8] * Ps.x + k[9] * Ps.y + k[10] * Ps.z + k[11]);
            if (q.z < 1.0f || k[21] != 0.0f) continue;  // sky from the current frame only
            float u = k[12] * q.x / q.z + k[14], v = k[13] * q.y / q.z + k[15];
            int Wc = int(k[19]), Hc = int(k[20]);
            if (u < 0.0f || v < 0.0f || u >= float(Wc - 1) || v >= float(Hc - 1)) continue;
            int gu = min(int(u) / stride_s, GW_s - 1), gv = min(int(v) / stride_s, GH_s - 1);
            if (vdep[(c * GH_s + gv) * GW_s + gu] > 0.0f) continue;  // the camera sees geometry there
            int u0 = int(u), v0 = int(v);
            device const uchar* im = img + off[c];
            uint a = (uint(v0) * uint(Wc) + uint(u0)) * 3u;
            float3 col = float3(im[a], im[a + 1], im[a + 2]) / 255.0f;
            float br = (col.x + col.y + col.z) / 3.0f;
            float sat = max(col.x, max(col.y, col.z)) - min(col.x, min(col.y, col.z));
            if (!(br > 0.45f && (col.z > col.x + 0.02f || (sat < 0.12f && br > 0.6f)))) continue;
            float3 cdir = normalize(Ps - float3(k[16], k[17], k[18]));
            float w = exp((dot(dir, cdir) - 1.0f) * 50.0f) + 1e-4f;
            sacc += col * w;
            sw += w;
        }
        if (sw > 0.0f) {
            float3 t = sacc / sw;
            out[i * 3] = t.x; out[i * 3 + 1] = t.y; out[i * 3 + 2] = t.z;
            sky_out[i] = 1.0f;
        }
        return;
    }
    float3 r = float3((px - prm[2]) / prm[0] * d, (py - prm[3]) / prm[1] * d, d);
    float3 P = float3(prm[4] * r.x + prm[5] * r.y + prm[6] * r.z + prm[7],
                      prm[8] * r.x + prm[9] * r.y + prm[10] * r.z + prm[11],
                      prm[12] * r.x + prm[13] * r.y + prm[14] * r.z + prm[15]);
    float3 vdir = normalize(P - float3(prm[7], prm[11], prm[15]));
    int stride = int(prm[19]), GH = int(prm[20]), GW = int(prm[21]);
    float sharp = prm[22];
    float high = P.z - prm[23];
    float3 acc = float3(0.0f), acc1 = float3(0.0f);
    float wsum = 0.0f, wsum1 = 0.0f;
    for (int c = 0; c < C; ++c) {
        device const float* k = cam + c * 24;
        if (k[21] < 0.0f) continue;  // empty memory slot
        float3 q = float3(k[0] * P.x + k[1] * P.y + k[2] * P.z + k[3],
                          k[4] * P.x + k[5] * P.y + k[6] * P.z + k[7],
                          k[8] * P.x + k[9] * P.y + k[10] * P.z + k[11]);
        if (q.z < 0.5f) continue;
        float u = k[12] * q.x / q.z + k[14], v = k[13] * q.y / q.z + k[15];
        int Wc = int(k[19]), Hc = int(k[20]);
        if (u < 0.0f || v < 0.0f || u >= float(Wc - 1) || v >= float(Hc - 1)) continue;
        int gu = min(int(u) / stride, GW - 1), gv = min(int(v) / stride, GH - 1);
        float dc = vdep[(c * GH + gv) * GW + gu];
        if (dc <= 0.0f || fabs(q.z - dc) > 0.06f * dc + 0.15f) continue;
        int u0 = int(u), v0 = int(v);
        float fu = u - float(u0), fv = v - float(v0);
        device const uchar* im = img + off[c];
        uint a = (uint(v0) * uint(Wc) + uint(u0)) * 3u, b = a + 3u, e = a + uint(Wc) * 3u, f = e + 3u;
        float3 col = (float3(im[a], im[a + 1], im[a + 2]) * (1 - fu) * (1 - fv) + float3(im[b], im[b + 1], im[b + 2]) * fu * (1 - fv)
                    + float3(im[e], im[e + 1], im[e + 2]) * (1 - fu) * fv + float3(im[f], im[f + 1], im[f + 2]) * fu * fv) / 255.0f;
        // tree tops / roof edges: the photo shows sky between leaves -> don't paste sky onto high geometry
        float br = (col.x + col.y + col.z) / 3.0f;
        float sat = max(col.x, max(col.y, col.z)) - min(col.x, min(col.y, col.z));
        if (high > 3.0f && br > 0.55f && (col.z > col.x + 0.04f || (sat < 0.08f && br > 0.75f))) continue;
        float3 cdir = normalize(P - float3(k[16], k[17], k[18]));
        float w = (exp((dot(vdir, cdir) - 1.0f) * sharp) + 1e-4f) * k[22];  // k[22]: recency weight
        if (k[21] < 0.5f) { acc += col * w; wsum += w; }  // tier 0: current frame
        else { acc1 += col * w; wsum1 += w; }  // tier 1: past keyframes (texture memory)
    }
    if (wsum > 0.0f || wsum1 > 0.0f) {
        float3 t = wsum > 0.0f ? acc / wsum : acc1 / wsum1;
        out[i * 3] = t.x; out[i * 3 + 1] = t.y; out[i * 3 + 2] = t.z;
        obs_out[i] = 1.0f;  // this pixel shows a real photo of the surface (current frame or texture memory)
    }
}
"""

_LIB = None
_EGO: dict = {}


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(_SRC)
    return _LIB


@dataclass
class TextureViews:
    depth: torch.Tensor  # C x GH x GW visibility depth (0 = not a texture source), grid = image / stride
    stride: int
    flat: torch.Tensor  # all full-resolution images concatenated (uint8 HWC)
    offsets: torch.Tensor  # C start offsets into flat (int32)
    cam_prm: torch.Tensor  # C x 24 camera parameters (see kernel)

    @staticmethod
    def from_map(fs, gaussians, dev: torch.device, stride: int = 8) -> "TextureViews":
        """Visibility depth = the map itself rendered from each real camera (shadow-map style)."""
        from rv.splat.learned_source import ego_mask_grid
        from rv.splat.raster_metal import depth_multi

        cams = list(fs.images)
        sizes = [(fs.images[c].shape[0] // stride, fs.images[c].shape[1] // stride) for c in cams]
        GH, GW = max(s[0] for s in sizes), max(s[1] for s in sizes)
        Ks = torch.tensor(np.stack([fs.K[c] for c in cams]), dtype=torch.float32, device=dev) / stride
        Ks[:, 2, 2] = 1.0
        T_cw = torch.tensor(np.stack([np.linalg.inv(fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c]) for c in cams]),
                            dtype=torch.float32, device=dev)
        depths = depth_multi(gaussians.xyz, gaussians.radius, T_cw, Ks, sizes, max_radius_px=3.0)
        D = torch.zeros(len(cams), GH, GW, device=dev)
        for i, c in enumerate(cams):
            gh, gw = sizes[i]
            d = torch.where(torch.isfinite(depths[i]), depths[i], torch.full_like(depths[i], 1e4))
            # fill pinholes, then grow nearer surfaces by a cell so image pixels at object edges are never
            # pasted onto the background behind them (conservative visibility)
            d = -F.max_pool2d(-d[None, None], 3, 1, 1)[0, 0]
            if (c, gh, gw) not in _EGO:  # calibration-only, cache
                _EGO[(c, gh, gw)] = torch.from_numpy(ego_mask_grid(Ks[i].cpu().numpy().astype(np.float64), fs.T_ego_cam[c], gh, gw,
                                                                   body=True)).to(dev)
            D[i, :gh, :gw] = torch.where(_EGO[(c, gh, gw)] | (d >= 1e4), torch.zeros_like(d), d)  # own hood/trunk: no texture
        return TextureViews.from_frame(fs, D, stride, dev)

    @staticmethod
    def from_frame(fs, depth: torch.Tensor, stride: int, dev: torch.device) -> "TextureViews":
        cams = list(fs.images)
        T_wc = np.stack([fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c] for c in cams])
        T_cw = np.linalg.inv(T_wc)
        imgs = [np.ascontiguousarray(fs.images[c]).reshape(-1) for c in cams]
        offsets = np.concatenate([[0], np.cumsum([im.size for im in imgs])[:-1]]).astype(np.int32)
        prm = np.zeros((len(cams), 24), np.float32)
        for i, c in enumerate(cams):
            K = fs.K[c]
            prm[i, :12] = T_cw[i, :3, :4].reshape(-1)
            prm[i, 12:16] = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
            prm[i, 16:19] = T_wc[i, :3, 3]
            prm[i, 19:21] = [fs.images[c].shape[1], fs.images[c].shape[0]]
            prm[i, 21:23] = [0.0, 1.0]  # tier 0 (current), recency weight 1
        return TextureViews(depth.contiguous(), stride, torch.from_numpy(np.concatenate(imgs)).to(dev),
                            torch.from_numpy(offsets).to(dev), torch.from_numpy(prm).to(dev))


def retexture(rgb: torch.Tensor, depth: torch.Tensor, alpha: torch.Tensor, K_v: torch.Tensor, T_wc_v: torch.Tensor,
              views: TextureViews, ground_z: float = 0.0, sharpness: float = 25.0, return_observed: bool = False):
    """rgb H x W x 3, depth H x W (inf = empty) from the virtual camera -> (re-textured rgb, real-sky mask H x W)
    [, observed mask H x W: pixels showing a real photo of their surface]."""
    H, W = depth.shape
    dev = depth.device
    from rv import cuda_kernels

    cuda = cuda_kernels.available(dev)
    if dev.type != "mps" and not cuda:
        o, sk, ob = _retexture_torch(rgb, depth, alpha, K_v, T_wc_v, views, ground_z, sharpness, with_obs=True)
        return (o, sk, ob) if return_observed else (o, sk)
    C, GH, GW = views.depth.shape
    prm = torch.tensor([float(K_v[0, 0]), float(K_v[1, 1]), float(K_v[0, 2]), float(K_v[1, 2])]
                       + T_wc_v[:3, :4].reshape(-1).tolist()
                       + [W, H, C, views.stride, GH, GW, sharpness, ground_z], dtype=torch.float32, device=dev)
    out = torch.empty(H * W * 3, device=dev)
    sky = torch.empty(H * W, device=dev)
    obs = torch.empty(H * W, device=dev)
    d = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, 1e9)).contiguous()
    if cuda:
        cuda_kernels.lib().retexture(out, rgb.float().contiguous(), d.float(), alpha.float().contiguous(), prm,
                                     views.cam_prm.float().contiguous(), views.offsets.int().contiguous(),
                                     views.flat.contiguous(), views.depth.float().contiguous(), sky, obs, H * W)
    else:
        _lib().retexture(out, rgb.contiguous(), d, alpha.contiguous(), prm, views.cam_prm, views.offsets, views.flat,
                         views.depth, sky, obs, threads=H * W)
    if return_observed:
        return out.view(H, W, 3), sky.view(H, W), obs.view(H, W)
    return out.view(H, W, 3), sky.view(H, W)


def fill_sky(rgb: torch.Tensor, sky: torch.Tensor, region: torch.Tensor, fallback: torch.Tensor,
             levels: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Push-pull inpainting of the real sky: spread sampled sky (mask `sky`) into the rest of `region`
    (sky-direction pixels without geometry); far from any sample it fades into `fallback` (gradient)."""
    x = (rgb * sky[..., None]).permute(2, 0, 1)[None]
    w = sky[None, None].float()
    pyr = [(x, w)]
    for _ in range(levels):  # push: weighted downsampling
        x, w = F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(w, 2, ceil_mode=True)
        pyr.append((x, w))
    cx, cw = pyr[-1]
    fb = lambda t: F.interpolate(fallback.permute(2, 0, 1)[None], size=t.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
    a = (cw * 50).clamp(max=1)
    col = (cx / cw.clamp(min=1e-6)) * a + fb(cx) * (1 - a)
    for x, w in reversed(pyr[:-1]):  # pull: fill holes from the coarser level
        col_up = F.interpolate(col, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = (w * 1000).clamp(max=1)
        col = (x / w.clamp(min=1e-6)) * a + col_up * (1 - a)
    filled = col[0].permute(1, 2, 0)
    return torch.where(region[..., None], torch.where(sky[..., None] > 0, rgb, filled), rgb), region


class TextureMemory:
    """Ring buffer of past keyframes (photos + poses + visibility depth computed AT THAT TIME) on the GPU.

    Lets any virtual view take real photo pixels from whichever real view saw a surface: current cameras
    first, past keyframes for surfaces no current camera sees (road behind the car, sides of buildings).
    Visibility stored per keyframe means objects that occluded a surface back then still block it."""

    def __init__(self, n_slots: int = 6, interval_s: float = 0.5, half_life_s: float = 1.5):
        self.n, self.interval, self.half_life = n_slots, interval_s, half_life_s
        self.slots: list[tuple[float, TextureViews]] = []
        self.last_t = -1e9

    def push(self, t: float, views: TextureViews) -> None:
        if t - self.last_t >= self.interval - 1e-3:
            self.slots.append((t, views))
            self.slots = self.slots[-self.n :]
            self.last_t = t

    def combined(self, t: float, current: TextureViews) -> TextureViews:
        """Current frame (tier 0) + stored keyframes (tier 1, older = lower weight) as one TextureViews."""
        past = [(ts, v) for ts, v in self.slots if v is not current and ts < t - 1e-3]
        if not past:
            return current
        views = [current] + [v for _, v in past]
        prms = [current.cam_prm]
        for ts, v in past:
            p = v.cam_prm.clone()
            p[:, 21] = 1.0
            p[:, 22] = 0.5 ** ((t - ts) / self.half_life)
            prms.append(p)
        flat = torch.cat([v.flat for v in views])
        base = np.cumsum([0] + [v.flat.numel() for v in views[:-1]])
        offs = torch.cat([v.offsets + int(b) for v, b in zip(views, base)])
        GH = max(v.depth.shape[1] for v in views)
        GW = max(v.depth.shape[2] for v in views)
        depth = torch.cat([F.pad(v.depth, (0, GW - v.depth.shape[2], 0, GH - v.depth.shape[1])) for v in views])
        return TextureViews(depth.contiguous(), current.stride, flat, offs.int(), torch.cat(prms).contiguous())


def _sample_flat(views: "TextureViews", c: int, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of camera c's uint8 HWC image (stored flat) at pixel coords u, v -> N x 3 float."""
    Wc, Hc = int(views.cam_prm[c, 19]), int(views.cam_prm[c, 20])
    img = views.flat[int(views.offsets[c]): int(views.offsets[c]) + Wc * Hc * 3].view(Hc, Wc, 3).float() / 255.0
    grid = torch.stack([u / (Wc - 1) * 2 - 1, v / (Hc - 1) * 2 - 1], -1).view(1, 1, -1, 2)
    return F.grid_sample(img.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=True)[0, :, 0].T


def _retexture_torch(rgb, depth, alpha, K_v, T_wc_v, views, ground_z, sharpness, with_obs: bool = False):
    """PyTorch port of the Metal kernel (CUDA / CPU). Same tiers, visibility test and sky dome."""
    H, W = depth.shape
    dev = depth.device
    C, GH, GW = views.depth.shape
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    rc = torch.stack([(uu - K_v[0, 2]) / K_v[0, 0], (vv - K_v[1, 2]) / K_v[1, 1], torch.ones_like(uu)], -1).view(-1, 3)
    R, t = T_wc_v[:3, :3], T_wc_v[:3, 3]
    d = depth.reshape(-1)
    geo = torch.isfinite(d) & (d < 1e8) & (alpha.reshape(-1) >= 0.3)
    P = (rc * torch.where(geo, d, torch.zeros_like(d))[:, None]) @ R.T + t
    dirs = F.normalize(rc @ R.T, dim=-1)
    out = rgb.reshape(-1, 3).clone()
    sky_out = torch.zeros(H * W, device=dev)
    acc0, w0 = torch.zeros(H * W, 3, device=dev), torch.zeros(H * W, device=dev)
    acc1, w1 = torch.zeros_like(acc0), torch.zeros_like(w0)
    sacc, sw = torch.zeros_like(acc0), torch.zeros_like(w0)
    sky_ok = ~geo & (dirs[:, 2] >= 0.03)
    Ps = t + dirs * 3000.0
    for c in range(C):
        k = views.cam_prm[c]
        if float(k[21]) < 0:
            continue
        Tc = k[:12].view(3, 4)
        Wc, Hc = float(k[19]), float(k[20])
        for mode in ("geo", "sky"):
            if mode == "sky" and float(k[21]) != 0.0:
                continue
            sel = geo if mode == "geo" else sky_ok
            idx = torch.nonzero(sel).squeeze(1)
            if idx.numel() == 0:
                continue
            X = (P if mode == "geo" else Ps)[idx]
            q = X @ Tc[:, :3].T + Tc[:, 3]
            z = q[:, 2]
            u = k[12] * q[:, 0] / z.clamp(min=1e-3) + k[14]
            v = k[13] * q[:, 1] / z.clamp(min=1e-3) + k[15]
            ok = (z > (0.5 if mode == "geo" else 1.0)) & (u >= 0) & (v >= 0) & (u < Wc - 1) & (v < Hc - 1)
            gu = (u / views.stride).long().clamp(0, GW - 1)
            gv = (v / views.stride).long().clamp(0, GH - 1)
            dc = views.depth[c, gv, gu]
            ok = ok & ((dc > 0) & ((z - dc).abs() <= 0.06 * dc + 0.15) if mode == "geo" else (dc <= 0))
            idx, u, v = idx[ok], u[ok], v[ok]
            if idx.numel() == 0:
                continue
            col = _sample_flat(views, c, u, v)
            br = col.mean(1)
            sat = col.max(1).values - col.min(1).values
            skyish = (br > 0.55) & ((col[:, 2] > col[:, 0] + 0.04) | ((sat < 0.08) & (br > 0.75)))
            cdir = F.normalize((P if mode == "geo" else Ps)[idx] - k[16:19], dim=-1)
            vd = F.normalize(P[idx] - t, dim=-1) if mode == "geo" else dirs[idx]
            w = (torch.exp(((vd * cdir).sum(-1) - 1) * (sharpness if mode == "geo" else 50.0)) + 1e-4)
            if mode == "geo":
                keep = ~(((P[idx, 2] - ground_z) > 3.0) & skyish)
                idx, col, w = idx[keep], col[keep], (w * k[22])[keep]
                if float(k[21]) < 0.5:
                    acc0.index_add_(0, idx, col * w[:, None]); w0.index_add_(0, idx, w)
                else:
                    acc1.index_add_(0, idx, col * w[:, None]); w1.index_add_(0, idx, w)
            else:
                skyc = (br > 0.45) & ((col[:, 2] > col[:, 0] + 0.02) | ((sat < 0.12) & (br > 0.6)))
                idx, col, w = idx[skyc], col[skyc], w[skyc]
                sacc.index_add_(0, idx, col * w[:, None]); sw.index_add_(0, idx, w)
    t0 = w0 > 0
    t1 = ~t0 & (w1 > 0)
    out[t0] = acc0[t0] / w0[t0, None]
    out[t1] = acc1[t1] / w1[t1, None]
    s = sw > 0
    out[s] = sacc[s] / sw[s, None]
    sky_out[s] = 1.0
    if with_obs:
        return out.view(H, W, 3), sky_out.view(H, W), (t0 | t1).float().view(H, W)
    return out.view(H, W, 3), sky_out.view(H, W)
