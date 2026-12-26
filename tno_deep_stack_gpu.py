from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

@dataclass
class DeepTrackCandidate:
    x0: float
    y0: float
    vx_px_hr: float
    vy_px_hr: float
    speed_px_hr: float
    stack_snr: float
    per_night_snr: List[float]
    in_bounds_nights: int
    detected_nights: int
    empty_in_bounds_nights: int
    passed_continuity: bool
    note: str = ""

def _robust_rms_2d(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 1.0
    med = float(np.median(valid))
    return max(1.4826 * float(np.median(np.abs(valid - med))), 1e-6)

def _trimmed_stack_torch(cube: torch.Tensor, drop_top: int = 1, drop_bottom: int = 0) -> torch.Tensor:
    n = cube.shape[0]
    if n <= drop_top + drop_bottom + 1:
        return torch.nanmedian(cube, dim=0).values
    finite_mask = torch.isfinite(cube)
    valid_counts = finite_mask.sum(dim=0)
    safe_hi = torch.where(finite_mask, cube, torch.full_like(cube, 1e9))
    sorted_vals, _ = torch.sort(safe_hi, dim=0)
    idx = torch.arange(n, device=cube.device).view(n, 1, 1)
    keep = (idx >= drop_bottom) & (idx < (valid_counts.unsqueeze(0) - drop_top))
    too_few = keep.sum(dim=0) == 0
    final_keep = torch.where(too_few.unsqueeze(0), idx < valid_counts.unsqueeze(0), keep)
    denom = final_keep.sum(dim=0).clamp(min=1).to(cube.dtype)
    out = torch.where(final_keep, sorted_vals, torch.zeros_like(sorted_vals)).sum(dim=0) / denom
    return torch.where(valid_counts >= max(2, n // 2), out, torch.full_like(out, float("nan")))

def _shift_cube_grid_sample(cube: torch.Tensor, dt_hr: torch.Tensor, vx_px_hr: float, vy_px_hr: float) -> torch.Tensor:
    n, h, w = cube.shape
    device = cube.device
    valid = torch.isfinite(cube).to(cube.dtype)
    img0 = torch.where(torch.isfinite(cube), cube, torch.zeros_like(cube))
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=cube.dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=cube.dtype),
        indexing="ij",
    )
    dx_norm = (vx_px_hr * dt_hr) * (2.0 / max(w - 1, 1))
    dy_norm = (vy_px_hr * dt_hr) * (2.0 / max(h - 1, 1))
    grid = torch.stack([xx.unsqueeze(0) + dx_norm.view(n, 1, 1), yy.unsqueeze(0) + dy_norm.view(n, 1, 1)], dim=-1)
    warped = F.grid_sample(torch.stack([img0, valid], dim=1), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return torch.where(warped[:, 1] > 0.85, warped[:, 0], torch.full_like(warped[:, 0], float("nan")))

def build_velocity_grid(v_min_px_hr=0.08, v_max_px_hr=1.5, v_step_px_hr=0.08, angle_step_deg=10.0) -> List[Tuple[float, float]]:
    vels = []
    for r in np.arange(v_min_px_hr, v_max_px_hr + 1e-9, v_step_px_hr):
        for deg in np.arange(0.0, 360.0, angle_step_deg):
            rad = math.radians(float(deg))
            vels.append((float(r * math.cos(rad)), float(r * math.sin(rad))))
    return vels

def check_all_nights_continuity(imgs_np, mjds_np, x0, y0, vx_px_hr, vy_px_hr, rms_per_night=None, aperture_r=1, detect_sigma=1.5, max_empty_in_bounds=0, edge_margin=4):
    n, h, w = imgs_np.shape
    t0 = float(mjds_np[0])
    if rms_per_night is None:
        rms_per_night = np.array([_robust_rms_2d(imgs_np[i]) for i in range(n)], dtype=np.float32)
    per_night_snr, in_bounds, detected, empty = [], 0, 0, 0
    for i in range(n):
        dt_hr = (float(mjds_np[i]) - t0) * 24.0
        ix, iy = int(round(x0 + vx_px_hr * dt_hr)), int(round(y0 + vy_px_hr * dt_hr))
        if not (edge_margin <= ix < w - edge_margin and edge_margin <= iy < h - edge_margin):
            per_night_snr.append(float("nan"))
            continue
        patch = imgs_np[i, iy - aperture_r:iy + aperture_r + 1, ix - aperture_r:ix + aperture_r + 1]
        if not np.any(np.isfinite(patch)):
            per_night_snr.append(float("nan"))
            continue
        in_bounds += 1
        n_pix = int(np.sum(np.isfinite(patch)))
        snr_i = float(np.nansum(patch)) / max(math.sqrt(n_pix) * float(rms_per_night[i]), 1e-6)
        per_night_snr.append(snr_i)
        if snr_i >= detect_sigma:
            detected += 1
        else:
            empty += 1
    passed = (in_bounds >= 3) and (empty <= max_empty_in_bounds)
    note = f"OK: {detected}/{in_bounds} nights" if passed else f"REJECT: {empty} empty night(s) ({detected}/{in_bounds})"
    return passed, per_night_snr, in_bounds, detected, empty, note

def _find_top_peaks(img, threshold, min_dist=8, max_peaks=3):
    work = np.where(np.isfinite(img), img, -np.inf).copy()
    h, w = work.shape
    peaks = []
    for _ in range(max_peaks):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if not math.isfinite(val) or val < threshold:
            break
        py, px = divmod(idx, w)
        peaks.append((px, py, val))
        work[max(0, py - min_dist):min(h, py + min_dist + 1), max(0, px - min_dist):min(w, px + min_dist + 1)] = -np.inf
    return peaks

def _refine_track(sm, dt_hr, x0, y0, vx, vy, dv, edge=4):
    """V15: ปรับ (x0,y0,vx,vy) ละเอียดขึ้นภายในเซลล์ความเร็ว (เซลล์ quantize ทำให้ตำแหน่งคืนท้ายคลาดได้ ~2 px)"""
    n, h, w = sm.shape
    offs = np.linspace(-dv, dv, 9)
    dpos = np.arange(-1.0, 2.0)
    VX, VY, DX, DY = np.meshgrid(offs, offs, dpos, dpos, indexing="ij")
    VX, VY = vx + VX.ravel(), vy + VY.ravel()
    XS, YS = x0 + DX.ravel(), y0 + DY.ravel()
    score = np.zeros(VX.shape, dtype=np.float64)
    valid = np.ones(VX.shape, dtype=bool)
    for k in range(n):
        X = np.rint(XS + VX * dt_hr[k]).astype(int)
        Y = np.rint(YS + VY * dt_hr[k]).astype(int)
        inb = (X >= edge) & (X < w - edge) & (Y >= edge) & (Y < h - edge)
        valid &= inb
        score += np.where(inb, sm[k, np.clip(Y, 0, h - 1), np.clip(X, 0, w - 1)], 0.0)
    if not valid.any():
        return x0, y0, vx, vy
    score = np.where(valid, score, -np.inf)
    j = int(np.argmax(score))
    return float(XS[j]), float(YS[j]), float(VX[j]), float(VY[j])

def run_multinight_digital_tracking(imgs_np, mjds_np, vel_grid=None, stack_snr_thresh=5.0, drop_top=1, per_night_sigma=1.5, max_empty_in_bounds=0, edge_margin=8, dedup_radius_px=6.0, device=None, refine_dv=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    order = np.argsort(mjds_np)
    imgs_np, mjds_np = np.asarray(imgs_np[order], dtype=np.float32), np.asarray(mjds_np[order], dtype=np.float64)
    n = imgs_np.shape[0]
    rms_list = np.array([_robust_rms_2d(imgs_np[i]) for i in range(n)], dtype=np.float32)
    cube = torch.from_numpy(imgs_np / rms_list.reshape(n, 1, 1)).to(device)
    dt_hr = torch.from_numpy(((mjds_np - float(mjds_np[0])) * 24.0).astype(np.float32)).to(device)
    vel_grid = vel_grid or build_velocity_grid()
    raw = []
    sm_cube = None
    norm_np = None
    # V15: เซลล์ความเร็วหยาบ (smear 2-5 px) ทำให้พีคหายได้ ~20% -> คัดกรองหยาบที่ 0.8×เกณฑ์ แล้วปรับละเอียด+วัด SNR ใหม่ที่ตำแหน่งดีที่สุด
    coarse_thr = 0.8 * stack_snr_thresh if refine_dv else stack_snr_thresh
    dt_np = ((mjds_np - float(mjds_np[0])) * 24.0)
    with torch.no_grad():
        for vx, vy in vel_grid:
            stack_t = _trimmed_stack_torch(_shift_cube_grid_sample(cube, dt_hr, vx, vy), drop_top=drop_top)
            stack_t[:edge_margin, :] = stack_t[-edge_margin:, :] = stack_t[:, :edge_margin] = stack_t[:, -edge_margin:] = float("nan")
            # V15: คัดกรองบน GPU ก่อน (rms จาก subsample 1/9 พิกเซล) — ข้ามการดึง 2.4M px ลง CPU ถ้าไม่มีจุดเกินเกณฑ์
            sub = stack_t[::3, ::3].reshape(-1)
            sub = sub[torch.isfinite(sub)]
            if sub.numel() < 100:
                continue
            med_t = torch.median(sub)
            rms_t = (1.4826 * torch.median(torch.abs(sub - med_t))).clamp(min=1e-6)
            top_val = torch.where(torch.isfinite(stack_t), stack_t, torch.full_like(stack_t, -1e30)).max()
            if float(top_val / rms_t) < 0.97 * coarse_thr:
                continue
            stack_np = stack_t.detach().cpu().numpy()
            snr_map = stack_np / _robust_rms_2d(stack_np)
            for px, py, snr_val in _find_top_peaks(snr_map, coarse_thr):
                rvx, rvy = vx, vy
                if refine_dv:
                    if sm_cube is None:
                        sm_cube = np.stack([gaussian_filter(np.nan_to_num(imgs_np[i] / rms_list[i]), 1.5) for i in range(n)]).astype(np.float32)
                    if norm_np is None:
                        norm_np = (imgs_np / rms_list.reshape(n, 1, 1)).astype(np.float32)
                    px, py, rvx, rvy = _refine_track(sm_cube, dt_np, float(px), float(py), vx, vy, float(refine_dv))
                    vals = []
                    for k in range(n):
                        xk = int(round(px + rvx * dt_np[k])); yk = int(round(py + rvy * dt_np[k]))
                        if 0 <= xk < norm_np.shape[2] and 0 <= yk < norm_np.shape[1]:
                            vals.append(float(norm_np[k, yk, xk]))
                    vals = sorted(v for v in vals if math.isfinite(v))
                    if len(vals) < 3:
                        continue
                    keep_n = max(1, len(vals) - drop_top)
                    snr_val = float(np.mean(vals[:keep_n])) / _robust_rms_2d(stack_np)
                    if snr_val < 0.95 * stack_snr_thresh:
                        continue
                ok, p_snrs, in_b, det_n, emp_n, note = check_all_nights_continuity(imgs_np, mjds_np, float(px), float(py), rvx, rvy, rms_list, detect_sigma=per_night_sigma, max_empty_in_bounds=max_empty_in_bounds, edge_margin=edge_margin // 2)
                if ok:
                    raw.append(DeepTrackCandidate(float(px), float(py), rvx, rvy, math.hypot(rvx, rvy), float(snr_val), p_snrs, in_b, det_n, emp_n, ok, note))
    raw.sort(key=lambda c: c.stack_snr, reverse=True)
    kept = []
    for c in raw:
        if not any(math.hypot(c.x0 - k.x0, c.y0 - k.y0) < dedup_radius_px for k in kept):
            kept.append(c)
    return kept

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n, h, w = 5, 96, 96
    mjds = np.array([56540.0, 56541.0, 56542.0, 56543.0, 56544.0], dtype=np.float64)
    imgs = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)
    x0_t, y0_t, vx_t, vy_t = 32.0, 30.0, 0.18, 0.10
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        dt = (mjds[i] - mjds[0]) * 24.0
        imgs[i] += 2.6 * np.exp(-((xx - (x0_t + vx_t * dt)) ** 2 + (yy - (y0_t + vy_t * dt)) ** 2) / (2.0 * 1.1 ** 2))
    for i, (cx, cy) in [(1, (65, 60)), (2, (69, 60)), (3, (73, 60))]:
        imgs[i, cy, cx] += 80.0
    cands = run_multinight_digital_tracking(imgs, mjds, vel_grid=[(vx_t, vy_t), (0.167, 0.0), (0.0, 0.0), (-0.2, 0.15)], stack_snr_thresh=4.0)
    print(f"[TNO Deep Stack] Found {len(cands)} candidate(s) (device={'cuda' if torch.cuda.is_available() else 'cpu'})")
    for c in cands:
        print(f"  pos=({c.x0:.1f},{c.y0:.1f}) vs ({x0_t:.1f},{y0_t:.1f}) | v=({c.vx_px_hr:+.3f},{c.vy_px_hr:+.3f}) | stack_SNR={c.stack_snr:.2f} | {c.note}")
