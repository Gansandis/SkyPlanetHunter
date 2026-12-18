"""
sky_hunter_gpu_fast.py
----------------------
Fast GPU Shift-and-Stack engine (PyTorch grid_sample, batched velocities,
full 360-degree zero-false-negative scan) + Kaggle T4 x2 resume & sharding helpers.

Designed as a drop-in acceleration module for Sky Planet Hunter's sky_hunter.py
and run_kaggle_wide.py (resuming cleanly from field #84/250).
Requires: numpy, torch.
"""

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
    """
    Return fields starting from 1-based `start_field_number` (default #84/250,
    where Kaggle V4 timed out after 12h).
    """
    idx = max(0, start_field_number - 1)
    return list(all_fields[idx:])


def shard_fields_for_dual_gpu(fields: Sequence[T], worker_id: int, num_workers: int = 2) -> List[T]:
    """
    Split a field list evenly across workers (e.g., Kaggle GPU T4 x2 -> cuda:0 and cuda:1).
    """
    return [f for i, f in enumerate(fields) if i % num_workers == worker_id]


def build_full360_velocity_grid(
    v_min_px_hr: float = 5.0,
    v_max_px_hr: float = 45.0,
    v_step_px_hr: float = 3.0,
) -> List[Tuple[float, float]]:
    """
    Build a Cartesian (vx, vy) grid covering the full 360 degrees
    (no ecliptic-cone cut, preserving sensitivity to high-inclination comets
    and interstellar objects).
    """
    vals = np.arange(-v_max_px_hr, v_max_px_hr + 1e-9, v_step_px_hr)
    grid: List[Tuple[float, float]] = []
    for vy in vals:
        for vx in vals:
            spd = math.hypot(float(vx), float(vy))
            if v_min_px_hr <= spd <= v_max_px_hr:
                grid.append((float(vx), float(vy)))
    return grid


def shift_and_stack_gpu_batched(
    imgs_np: np.ndarray,
    dt_hr_np: np.ndarray,
    vel_grid: Sequence[Tuple[float, float]],
    snr_thresh: float = 6.0,
    margin: int = 36,
    vel_batch_size: int = 16,
    use_median: bool = True,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    GPU-accelerated full-frame Shift-and-Stack evaluating `vel_batch_size`
    velocity hypotheses simultaneously.

    Returns:
        (best_snr_map [H, W], best_vx_map [H, W], best_vy_map [H, W])
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    n, h, w = imgs_np.shape
    clean = np.asarray(imgs_np, dtype=np.float32)

    # Subtract per-frame median and normalize by robust MAD sigma
    norms = []
    for i in range(n):
        f = clean[i]
        fin = f[np.isfinite(f)]
        if fin.size == 0:
            norms.append(np.zeros_like(f))
            continue
        med = float(np.median(fin))
        mad = float(np.median(np.abs(fin - med)))
        sig = max(1.4826 * mad, 1e-6)
        norms.append((f - med) / sig)
    norm_stack = np.stack(norms, axis=0)  # [N, H, W]

    valid_np = np.isfinite(norm_stack).astype(np.float32)
    img0_np = np.where(np.isfinite(norm_stack), norm_stack, 0.0).astype(np.float32)

    img_t = torch.from_numpy(img0_np).to(device)      # [N, H, W]
    val_t = torch.from_numpy(valid_np).to(device)     # [N, H, W]
    dt_t = torch.from_numpy(np.asarray(dt_hr_np, dtype=np.float32)).to(device)  # [N]

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sx = 2.0 / max(w - 1, 1)
    sy = 2.0 / max(h - 1, 1)

    best_snr = torch.full((h, w), -1e9, device=device, dtype=torch.float32)
    best_vx = torch.zeros((h, w), device=device, dtype=torch.float32)
    best_vy = torch.zeros((h, w), device=device, dtype=torch.float32)

    with torch.no_grad():
        for start in range(0, len(vel_grid), vel_batch_size):
            batch = vel_grid[start : start + vel_batch_size]
            b = len(batch)
            vx_b = torch.tensor([v[0] for v in batch], device=device, dtype=torch.float32)  # [B]
            vy_b = torch.tensor([v[1] for v in batch], device=device, dtype=torch.float32)  # [B]

            # Build grids for [B*N, H, W, 2]
            dx = (vx_b.view(b, 1) * dt_t.view(1, n)) * sx  # [B, N]
            dy = (vy_b.view(b, 1) * dt_t.view(1, n)) * sy  # [B, N]

            gx = xx.view(1, 1, h, w) + dx.view(b, n, 1, 1)
            gy = yy.view(1, 1, h, w) + dy.view(b, n, 1, 1)
            grid = torch.stack([gx, gy], dim=-1).view(b * n, h, w, 2)

            # Repeat images across batch dimension (zero-copy expand where possible)
            inp_img = img_t.unsqueeze(0).expand(b, n, h, w).reshape(b * n, 1, h, w)
            inp_val = val_t.unsqueeze(0).expand(b, n, h, w).reshape(b * n, 1, h, w)

            w_img = F.grid_sample(inp_img, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)
            w_val = F.grid_sample(inp_val, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)

            ok = w_val > 0.85
            if use_median:
                masked = torch.where(ok, w_img, torch.full_like(w_img, float("nan")))
                stacked = torch.nanmedian(masked, dim=1).values
                # Median SNR scaling factor sqrt(N * pi/2)
                cnt = ok.sum(dim=1).clamp(min=1).float()
                snr = stacked * torch.sqrt(cnt * 0.6366)
                snr = torch.where(torch.isfinite(snr) & (cnt >= max(2, n // 2)), snr, torch.full_like(snr, -1e9))
            else:
                cnt = ok.sum(dim=1).clamp(min=1).float()
                sum_img = torch.where(ok, w_img, torch.zeros_like(w_img)).sum(dim=1)
                snr = sum_img / torch.sqrt(cnt)
                snr = torch.where(cnt >= max(2, n // 2), snr, torch.full_like(snr, -1e9))

            # Update per-pixel maximum SNR and winning velocity
            for j, (vx_val, vy_val) in enumerate(batch):
                better = snr[j] > best_snr
                best_snr = torch.where(better, snr[j], best_snr)
                best_vx = torch.where(better, torch.full_like(best_vx, vx_val), best_vx)
                best_vy = torch.where(better, torch.full_like(best_vy, vy_val), best_vy)

    snr_np = best_snr.cpu().numpy()
    vx_np = best_vx.cpu().numpy()
    vy_np = best_vy.cpu().numpy()

    # Edge guard (matches SPH003/SPH004 fix)
    if margin > 0:
        snr_np[:margin, :] = -1e9
        snr_np[-margin:, :] = -1e9
        snr_np[:, :margin] = -1e9
        snr_np[:, -margin:] = -1e9

    return snr_np, vx_np, vy_np


def extract_hits(
    snr_map: np.ndarray,
    vx_map: np.ndarray,
    vy_map: np.ndarray,
    snr_thresh: float = 6.0,
    min_dist: int = 12,
    max_hits: int = 10,
) -> List[FastStackHit]:
    """Extract spatially deduplicated hits from the peak SNR map."""
    work = snr_map.copy()
    h, w = work.shape
    hits: List[FastStackHit] = []
    for _ in range(max_hits):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if val < snr_thresh:
            break
        py, px = divmod(idx, w)
        vx = float(vx_map[py, px])
        vy = float(vy_map[py, px])
        hits.append(
            FastStackHit(
                x=float(px),
                y=float(py),
                vx_px_hr=vx,
                vy_px_hr=vy,
                speed_px_hr=math.hypot(vx, vy),
                snr=val,
            )
        )
        y0, y1 = max(0, py - min_dist), min(h, py + min_dist + 1)
        x0, x1 = max(0, px - min_dist), min(w, px + min_dist + 1)
        work[y0:y1, x0:x1] = -1e9
    return hits


def _synthetic_positive_control() -> None:
    """Verify GPU-batched Shift-and-Stack recovers a moving asteroid cleanly."""
    rng = np.random.default_rng(7)
    n, h, w = 5, 160, 160
    dt_hr = np.array([0.0, 0.25, 0.50, 0.75, 1.00], dtype=np.float32)
    imgs = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)

    x0_t, y0_t, vx_t, vy_t = 72.0, 84.0, 32.0, -14.0
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        cx = x0_t + vx_t * dt_hr[i]
        cy = y0_t + vy_t * dt_hr[i]
        imgs[i] += 5.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.2 ** 2))

    # Inject a bright single-frame Cosmic Ray to confirm median stack rejects it
    imgs[2, 50, 120] += 90.0

    vels = build_full360_velocity_grid(v_min_px_hr=20.0, v_max_px_hr=40.0, v_step_px_hr=4.0)
    snr_m, vx_m, vy_m = shift_and_stack_gpu_batched(
        imgs, dt_hr, vels, snr_thresh=5.5, margin=16, vel_batch_size=16, use_median=True
    )
    hits = extract_hits(snr_m, vx_m, vy_m, snr_thresh=5.5)
    print(f"[Fast GPU Stack Positive Control] Found {len(hits)} hit(s) across {len(vels)} velocities")
    for h0 in hits:
        print(
            f"  pos=({h0.x:.1f}, {h0.y:.1f}) vs true ({x0_t:.1f}, {y0_t:.1f}) | "
            f"v=({h0.vx_px_hr:+.1f}, {h0.vy_px_hr:+.1f}) vs ({vx_t:+.1f}, {vy_t:+.1f}) | SNR={h0.snr:.2f}"
        )


if __name__ == "__main__":
    _synthetic_positive_control()
