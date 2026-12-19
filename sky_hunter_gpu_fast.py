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

def build_full360_velocity_grid(v_min_px_hr: float = 5.0, v_max_px_hr: float = 45.0, v_step_px_hr: float = 3.0) -> List[Tuple[float, float]]:
    vals = np.arange(-v_max_px_hr, v_max_px_hr + 1e-9, v_step_px_hr)
    return [(float(vx), float(vy)) for vy in vals for vx in vals if v_min_px_hr <= math.hypot(float(vx), float(vy)) <= v_max_px_hr]

def shift_and_stack_gpu_batched(
    imgs_np: np.ndarray,
    dt_hr_np: np.ndarray,
    vel_grid: Sequence[Tuple[float, float]],
    snr_thresh: float = 6.0,
    margin: int = 36,
    vel_batch_size: int = 16,
    use_median: bool = True,
    min_valid_frames: Optional[int] = None,
    mask_border_px: int = 3,
    device: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    n, h, w = imgs_np.shape
    clean = np.asarray(imgs_np, dtype=np.float32)
    norms = []
    for i in range(n):
        f = clean[i]
        fin = f[np.isfinite(f)]
        if fin.size == 0:
            norms.append(np.zeros_like(f))
            continue
        med = float(np.median(fin))
        sig = max(1.4826 * float(np.median(np.abs(fin - med))), 1e-6)
        norms.append((f - med) / sig)
    norm_stack = np.stack(norms, axis=0)
    valid_np = np.isfinite(norm_stack).astype(np.float32)
    img0_np = np.where(np.isfinite(norm_stack), norm_stack, 0.0).astype(np.float32)

    img_t = torch.from_numpy(img0_np).to(device)
    val_t = torch.from_numpy(valid_np).to(device)
    dt_t = torch.from_numpy(np.asarray(dt_hr_np, dtype=np.float32)).to(device)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sx, sy = 2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)
    best_snr = torch.full((h, w), -1e9, device=device, dtype=torch.float32)
    best_vx = torch.zeros((h, w), device=device, dtype=torch.float32)
    best_vy = torch.zeros((h, w), device=device, dtype=torch.float32)

    with torch.no_grad():
        for start in range(0, len(vel_grid), vel_batch_size):
            batch = vel_grid[start:start + vel_batch_size]
            b = len(batch)
            vx_b = torch.tensor([v[0] for v in batch], device=device, dtype=torch.float32)
            vy_b = torch.tensor([v[1] for v in batch], device=device, dtype=torch.float32)
            dx = (vx_b.view(b, 1) * dt_t.view(1, n)) * sx
            dy = (vy_b.view(b, 1) * dt_t.view(1, n)) * sy
            grid = torch.stack([xx.view(1,1,h,w) + dx.view(b,n,1,1), yy.view(1,1,h,w) + dy.view(b,n,1,1)], dim=-1).view(b*n, h, w, 2)
            w_img = F.grid_sample(img_t.unsqueeze(0).expand(b,n,h,w).reshape(b*n,1,h,w), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)
            w_val = F.grid_sample(val_t.unsqueeze(0).expand(b,n,h,w).reshape(b*n,1,h,w), grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, n, h, w)

            ok = w_val > 0.95
            if mask_border_px > 0:
                k = 2 * mask_border_px + 1
                eroded = -F.max_pool2d(-ok.float().view(b*n, 1, h, w), kernel_size=k, stride=1, padding=mask_border_px)
                ok = (eroded > 0.99).view(b, n, h, w)
            req_cnt = min_valid_frames if min_valid_frames is not None else max(3, n - 1)
            cnt_raw = ok.sum(dim=1).float()
            cnt = cnt_raw.clamp(min=1.0)
            if use_median:
                masked = torch.where(ok, w_img, torch.full_like(w_img, float("nan")))
                snr = torch.nanmedian(masked, dim=1).values * torch.sqrt(cnt * 0.6366)
                snr = torch.where(torch.isfinite(snr) & (cnt_raw >= req_cnt), snr, torch.full_like(snr, -1e9))
            else:
                snr = torch.where(ok, w_img, torch.zeros_like(w_img)).sum(dim=1) / torch.sqrt(cnt)
                snr = torch.where(cnt_raw >= req_cnt, snr, torch.full_like(snr, -1e9))

            for j, (vx_val, vy_val) in enumerate(batch):
                better = snr[j] > best_snr
                best_snr = torch.where(better, snr[j], best_snr)
                best_vx = torch.where(better, torch.full_like(best_vx, vx_val), best_vx)
                best_vy = torch.where(better, torch.full_like(best_vy, vy_val), best_vy)

    snr_np, vx_np, vy_np = best_snr.cpu().numpy(), best_vx.cpu().numpy(), best_vy.cpu().numpy()
    if margin > 0:
        snr_np[:margin, :] = -1e9; snr_np[-margin:, :] = -1e9
        snr_np[:, :margin] = -1e9; snr_np[:, -margin:] = -1e9
    return snr_np, vx_np, vy_np

def extract_hits(snr_map: np.ndarray, vx_map: np.ndarray, vy_map: np.ndarray, snr_thresh: float = 6.0, min_dist: int = 12, max_hits: int = 10) -> List[FastStackHit]:
    work = snr_map.copy()
    h, w = work.shape
    hits: List[FastStackHit] = []
    for _ in range(max_hits):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if val < snr_thresh:
            break
        py, px = divmod(idx, w)
        vx, vy = float(vx_map[py, px]), float(vy_map[py, px])
        hits.append(FastStackHit(float(px), float(py), vx, vy, math.hypot(vx, vy), val))
        work[max(0, py-min_dist):min(h, py+min_dist+1), max(0, px-min_dist):min(w, px+min_dist+1)] = -1e9
    return hits
