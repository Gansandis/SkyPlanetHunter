from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, TypeVar
import numpy as np
import torch
import torch.nn.functional as F

T = TypeVar("T")

@dataclass
class FastStackHit:
    x: float
    y: float
    vx_px_hr: float
    vy_px_hr: float
    speed_px_hr: float
    snr: float

def slice_fields_for_resume(all_fields: Sequence[T], start_field_number: int = 84) -> List[T]:
    return list(all_fields[max(0, start_field_number - 1):])

def shard_fields_for_dual_gpu(fields: Sequence[T], worker_id: int, num_workers: int = 2) -> List[T]:
    return [f for i, f in enumerate(fields) if i % num_workers == worker_id]

def build_full360_velocity_grid(v_min_px_hr=5.0, v_max_px_hr=45.0, v_step_px_hr=3.0) -> List[Tuple[float, float]]:
    vals = np.arange(-v_max_px_hr, v_max_px_hr + 1e-9, v_step_px_hr)
    return [(float(vx), float(vy)) for vy in vals for vx in vals if v_min_px_hr <= math.hypot(float(vx), float(vy)) <= v_max_px_hr]

def shift_and_stack_gpu_batched(imgs_np, dt_hr_np, vel_grid, snr_thresh=6.0, margin=36, vel_batch_size=16, use_median=True, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n, h, w = imgs_np.shape
    norms = []
    for f in np.asarray(imgs_np, dtype=np.float32):
        fin = f[np.isfinite(f)]
        if fin.size == 0:
            norms.append(np.zeros_like(f))
            continue
        med = float(np.median(fin))
        norms.append((f - med) / max(1.4826 * float(np.median(np.abs(fin - med))), 1e-6))
    ns = np.stack(norms, axis=0)
    img_t = torch.from_numpy(np.where(np.isfinite(ns), ns, 0.0).astype(np.float32)).to(device)
    val_t = torch.from_numpy(np.isfinite(ns).astype(np.float32)).to(device)
    dt_t = torch.from_numpy(np.asarray(dt_hr_np, dtype=np.float32)).to(device)
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h, device=device), torch.linspace(-1.0, 1.0, w, device=device), indexing="ij")
    sx, sy = 2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)
    best_snr = torch.full((h, w), -1e9, device=device)
    best_vx, best_vy = torch.zeros((h, w), device=device), torch.zeros((h, w), device=device)
    with torch.no_grad():
        for start in range(0, len(vel_grid), vel_batch_size):
            batch = vel_grid[start:start + vel_batch_size]
            b = len(batch)
            vx_b = torch.tensor([v[0] for v in batch], device=device)
            vy_b = torch.tensor([v[1] for v in batch], device=device)
            gx = xx.view(1, 1, h, w) + ((vx_b.view(b, 1) * dt_t.view(1, n)) * sx).view(b, n, 1, 1)
            gy = yy.view(1, 1, h, w) + ((vy_b.view(b, 1) * dt_t.view(1, n)) * sy).view(b, n, 1, 1)
            grid = torch.stack([gx, gy], dim=-1).view(b * n, h, w, 2)
            w_img = F.grid_sample(img_t.unsqueeze(0).expand(b, n, h, w).reshape(b * n, 1, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)
            w_val = F.grid_sample(val_t.unsqueeze(0).expand(b, n, h, w).reshape(b * n, 1, h, w), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)
            ok = w_val > 0.85
            cnt = ok.sum(dim=1).clamp(min=1).float()
            if use_median:
                snr = torch.nanmedian(torch.where(ok, w_img, torch.full_like(w_img, float("nan"))), dim=1).values * torch.sqrt(cnt * 0.6366)
                snr = torch.where(torch.isfinite(snr) & (cnt >= max(2, n // 2)), snr, torch.full_like(snr, -1e9))
            else:
                snr = torch.where(cnt >= max(2, n // 2), torch.where(ok, w_img, torch.zeros_like(w_img)).sum(dim=1) / torch.sqrt(cnt), torch.full_like(cnt, -1e9))
            for j, (vx_v, vy_v) in enumerate(batch):
                better = snr[j] > best_snr
                best_snr = torch.where(better, snr[j], best_snr)
                best_vx = torch.where(better, torch.full_like(best_vx, vx_v), best_vx)
                best_vy = torch.where(better, torch.full_like(best_vy, vy_v), best_vy)
    snr_np, vx_np, vy_np = best_snr.cpu().numpy(), best_vx.cpu().numpy(), best_vy.cpu().numpy()
    if margin > 0:
        snr_np[:margin, :] = snr_np[-margin:, :] = snr_np[:, :margin] = snr_np[:, -margin:] = -1e9
    return snr_np, vx_np, vy_np

def extract_hits(snr_map, vx_map, vy_map, snr_thresh=6.0, min_dist=12, max_hits=10):
    work, h, w, hits = snr_map.copy(), snr_map.shape[0], snr_map.shape[1], []
    for _ in range(max_hits):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if val < snr_thresh:
            break
        py, px = divmod(idx, w)
        vx, vy = float(vx_map[py, px]), float(vy_map[py, px])
        hits.append(FastStackHit(float(px), float(py), vx, vy, math.hypot(vx, vy), val))
        work[max(0, py - min_dist):min(h, py + min_dist + 1), max(0, px - min_dist):min(w, px + min_dist + 1)] = -1e9
    return hits

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n, h, w = 5, 160, 160
    dt_hr = np.array([0.0, 0.25, 0.50, 0.75, 1.00], dtype=np.float32)
    imgs = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)
    x0_t, y0_t, vx_t, vy_t = 72.0, 84.0, 32.0, -14.0
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        imgs[i] += 5.0 * np.exp(-((xx - (x0_t + vx_t * dt_hr[i])) ** 2 + (yy - (y0_t + vy_t * dt_hr[i])) ** 2) / (2.0 * 1.2 ** 2))
    imgs[2, 50, 120] += 90.0
    vels = build_full360_velocity_grid(20.0, 40.0, 4.0)
    hits = extract_hits(*shift_and_stack_gpu_batched(imgs, dt_hr, vels, snr_thresh=5.5, margin=16), snr_thresh=5.5)
    print(f"[Fast GPU Stack] Found {len(hits)} hit(s) across {len(vels)} velocities (device={'cuda' if torch.cuda.is_available() else 'cpu'})")
    for h0 in hits:
        print(f"  pos=({h0.x:.1f},{h0.y:.1f}) vs ({x0_t:.1f},{y0_t:.1f}) | v=({h0.vx_px_hr:+.1f},{h0.vy_px_hr:+.1f}) vs ({vx_t:+.1f},{vy_t:+.1f}) | SNR={h0.snr:.2f}")
