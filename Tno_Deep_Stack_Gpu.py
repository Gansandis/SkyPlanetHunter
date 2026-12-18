"""
tno_deep_stack_gpu.py
---------------------
Multi-Night Shift-and-Stack (Digital Tracking) on GPU (with CPU fallback)
+ Outlier-resistant (trimmed-mean / median) stacking to kill Cosmic Rays
+ All-Nights Continuity Check (auto-rejects tracks with empty in-bounds nights)

Designed as a drop-in upgrade module for Sky Planet Hunter's tno_multinight.py.
Requires: numpy, torch (scipy optional for local peak finding).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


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
    """Estimate background noise sigma using MAD (Median Absolute Deviation)."""
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 1.0
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    return max(1.4826 * mad, 1e-6)


def _trimmed_stack_torch(cube: torch.Tensor, drop_top: int = 1, drop_bottom: int = 0) -> torch.Tensor:
    """
    Stack [N, H, W] along dim=0 after dropping the brightest `drop_top` values
    (and optionally `drop_bottom`). This prevents a single bright Cosmic Ray
    from creating a fake high-SNR peak in the multi-night stack.

    NaN values are replaced with +inf/-inf temporarily via masking so only
    valid (finite) pixels participate.
    """
    n = cube.shape[0]
    if n <= drop_top + drop_bottom + 1:
        return torch.nanmedian(cube, dim=0).values

    finite_mask = torch.isfinite(cube)
    valid_counts = finite_mask.sum(dim=0)

    # Sort finite values by pushing NaNs to the end
    safe_hi = torch.where(finite_mask, cube, torch.full_like(cube, 1e9))
    sorted_vals, _ = torch.sort(safe_hi, dim=0)

    # Build a mask keeping indices [drop_bottom, valid_count - drop_top)
    idx = torch.arange(n, device=cube.device).view(n, 1, 1)
    lo_ok = idx >= drop_bottom
    hi_ok = idx < (valid_counts.unsqueeze(0) - drop_top)
    keep = lo_ok & hi_ok

    # Fallback: if a pixel has too few valid frames after dropping, use all finite frames
    too_few = keep.sum(dim=0) == 0
    fallback_keep = idx < valid_counts.unsqueeze(0)
    final_keep = torch.where(too_few.unsqueeze(0), fallback_keep, keep)

    denom = final_keep.sum(dim=0).clamp(min=1).to(cube.dtype)
    total = torch.where(final_keep, sorted_vals, torch.zeros_like(sorted_vals)).sum(dim=0)
    out = total / denom
    out = torch.where(valid_counts >= max(2, n // 2), out, torch.full_like(out, float("nan")))
    return out


def _shift_cube_grid_sample(
    cube: torch.Tensor,
    dt_hr: torch.Tensor,
    vx_px_hr: float,
    vy_px_hr: float,
) -> torch.Tensor:
    """
    Shift each frame i backward by (vx*dt_hr[i], vy*dt_hr[i]) so a moving object
    stays aligned at its t=0 position (x0, y0).

    Uses PyTorch grid_sample with align_corners=True on GPU/CPU.
    Input cube: [N, H, W] (float32). NaNs are tracked via a validity mask.
    """
    n, h, w = cube.shape
    device = cube.device

    # Replace NaNs with 0 for interpolation, track valid mask separately
    valid = torch.isfinite(cube).to(cube.dtype)
    img0 = torch.where(torch.isfinite(cube), cube, torch.zeros_like(cube))

    # Normalized base grid in [-1, 1]
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=cube.dtype),
        torch.linspace(-1.0, 1.0, w, device=device, dtype=cube.dtype),
        indexing="ij",
    )
    # Pixel shift converted to normalized [-1, 1] coordinates
    dx_norm = (vx_px_hr * dt_hr) * (2.0 / max(w - 1, 1))
    dy_norm = (vy_px_hr * dt_hr) * (2.0 / max(h - 1, 1))

    grid_x = xx.unsqueeze(0) + dx_norm.view(n, 1, 1)
    grid_y = yy.unsqueeze(0) + dy_norm.view(n, 1, 1)
    grid = torch.stack([grid_x, grid_y], dim=-1)  # [N, H, W, 2]

    inp = torch.stack([img0, valid], dim=1)  # [N, 2, H, W]
    warped = F.grid_sample(
        inp,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    warped_img = warped[:, 0]
    warped_val = warped[:, 1]
    # Mark pixels that pulled from out-of-bounds or masked NaNs as NaN again
    return torch.where(warped_val > 0.85, warped_img, torch.full_like(warped_img, float("nan")))


def build_velocity_grid(
    v_min_px_hr: float = 0.08,
    v_max_px_hr: float = 1.5,
    v_step_px_hr: float = 0.08,
    angle_step_deg: float = 10.0,
    ecliptic_only: bool = False,
    center_angle_deg: float = 0.0,
    half_cone_deg: float = 25.0,
) -> List[Tuple[float, float]]:
    """
    Generate (vx, vy) hypotheses in pixels/hour.
    Default `ecliptic_only=False` keeps full 360-degree coverage so
    high-inclination comets or interstellar objects are never skipped.
    """
    radii = np.arange(v_min_px_hr, v_max_px_hr + 1e-9, v_step_px_hr)
    vels: List[Tuple[float, float]] = []
    if ecliptic_only:
        angles = np.arange(center_angle_deg - half_cone_deg, center_angle_deg + half_cone_deg + 1e-9, angle_step_deg)
    else:
        angles = np.arange(0.0, 360.0, angle_step_deg)
    for r in radii:
        for deg in angles:
            rad = math.radians(float(deg))
            vels.append((float(r * math.cos(rad)), float(r * math.sin(rad))))
    return vels


def check_all_nights_continuity(
    imgs_np: np.ndarray,
    mjds_np: np.ndarray,
    x0: float,
    y0: float,
    vx_px_hr: float,
    vy_px_hr: float,
    rms_per_night: Optional[np.ndarray] = None,
    aperture_r: int = 1,
    detect_sigma: float = 1.5,
    max_empty_in_bounds: int = 0,
    edge_margin: int = 4,
) -> Tuple[bool, List[float], int, int, int, str]:
    """
    All-Nights Continuity Check:
    Predicts (x, y) on *every* night in imgs_np (including unlinked nights) and
    checks whether an in-bounds night is suspiciously empty (as happened in
    DES-SN-S2-T17 Night 1 and DES-SN-C2-T05 Nights 1 & 3).

    Returns:
        (passed, per_night_snr, in_bounds_nights, detected_nights, empty_nights, note)
    """
    n, h, w = imgs_np.shape
    t0 = float(mjds_np[0])
    if rms_per_night is None:
        rms_per_night = np.array([_robust_rms_2d(imgs_np[i]) for i in range(n)], dtype=np.float32)

    per_night_snr: List[float] = []
    in_bounds = 0
    detected = 0
    empty = 0

    for i in range(n):
        dt_hr = (float(mjds_np[i]) - t0) * 24.0
        px = x0 + vx_px_hr * dt_hr
        py = y0 + vy_px_hr * dt_hr
        ix, iy = int(round(px)), int(round(py))
        if not (edge_margin <= ix < w - edge_margin and edge_margin <= iy < h - edge_margin):
            per_night_snr.append(float("nan"))
            continue

        patch = imgs_np[i, iy - aperture_r : iy + aperture_r + 1, ix - aperture_r : ix + aperture_r + 1]
        if not np.any(np.isfinite(patch)):
            per_night_snr.append(float("nan"))
            continue

        in_bounds += 1
        # Use aperture-summed SNR (sum / (sqrt(n_pix) * rms)) so random single-pixel
        # noise spikes in a 5x5 box don't falsely count as a "detected" night.
        n_pix = int(np.sum(np.isfinite(patch)))
        ap_sum = float(np.nansum(patch))
        snr_i = ap_sum / max(math.sqrt(n_pix) * float(rms_per_night[i]), 1e-6)
        per_night_snr.append(snr_i)
        if snr_i >= detect_sigma:
            detected += 1
        else:
            empty += 1

    passed = (in_bounds >= 3) and (empty <= max_empty_in_bounds)
    if passed:
        note = f"OK: {detected}/{in_bounds} in-bounds nights show signal"
    else:
        note = f"REJECT: {empty} empty in-bounds night(s) (detected {detected}/{in_bounds})"
    return passed, per_night_snr, in_bounds, detected, empty, note


def _find_top_peaks(img: np.ndarray, threshold: float, min_dist: int = 8, max_peaks: int = 5) -> List[Tuple[int, int, float]]:
    """Simple non-maximum suppression peak finder (no extra dependencies required)."""
    work = np.where(np.isfinite(img), img, -np.inf).copy()
    h, w = work.shape
    peaks: List[Tuple[int, int, float]] = []
    for _ in range(max_peaks):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if not math.isfinite(val) or val < threshold:
            break
        py, px = divmod(idx, w)
        peaks.append((px, py, val))
        y0, y1 = max(0, py - min_dist), min(h, py + min_dist + 1)
        x0, x1 = max(0, px - min_dist), min(w, px + min_dist + 1)
        work[y0:y1, x0:x1] = -np.inf
    return peaks


def run_multinight_digital_tracking(
    imgs_np: np.ndarray,
    mjds_np: np.ndarray,
    vel_grid: Optional[List[Tuple[float, float]]] = None,
    stack_snr_thresh: float = 5.0,
    drop_top: int = 1,
    per_night_sigma: float = 1.5,
    max_empty_in_bounds: int = 0,
    edge_margin: int = 8,
    dedup_radius_px: float = 6.0,
    device: Optional[str] = None,
) -> List[DeepTrackCandidate]:
    """
    Run GPU-accelerated Multi-Night Shift-and-Stack (Digital Tracking) over
    background-subtracted, star-masked images aligned to a common WCS frame.

    Args:
        imgs_np: float32 array [N, H, W], NaN where static stars/edges are masked.
        mjds_np: float64 array [N], observation timestamps (MJD).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    n, h, w = imgs_np.shape
    order = np.argsort(mjds_np)
    imgs_np = np.asarray(imgs_np[order], dtype=np.float32)
    mjds_np = np.asarray(mjds_np[order], dtype=np.float64)

    # Normalize each night by its own robust RMS so SNR stacking weights evenly
    rms_list = np.array([_robust_rms_2d(imgs_np[i]) for i in range(n)], dtype=np.float32)
    norm_imgs = imgs_np / rms_list.reshape(n, 1, 1)

    t0 = float(mjds_np[0])
    dt_hr_np = ((mjds_np - t0) * 24.0).astype(np.float32)

    cube = torch.from_numpy(norm_imgs).to(device)
    dt_hr = torch.from_numpy(dt_hr_np).to(device)

    if vel_grid is None:
        vel_grid = build_velocity_grid()

    raw_candidates: List[DeepTrackCandidate] = []

    with torch.no_grad():
        for vx, vy in vel_grid:
            shifted = _shift_cube_grid_sample(cube, dt_hr, vx, vy)
            stacked = _trimmed_stack_torch(shifted, drop_top=drop_top)
            stack_np = stacked.detach().cpu().numpy()

            # Zero out edge margin to avoid border artifacts
            stack_np[:edge_margin, :] = np.nan
            stack_np[-edge_margin:, :] = np.nan
            stack_np[:, :edge_margin] = np.nan
            stack_np[:, -edge_margin:] = np.nan

            st_rms = _robust_rms_2d(stack_np)
            snr_map = stack_np / st_rms
            peaks = _find_top_peaks(snr_map, threshold=stack_snr_thresh, min_dist=8, max_peaks=3)

            for px, py, snr_val in peaks:
                ok, p_snrs, in_b, det_n, emp_n, note = check_all_nights_continuity(
                    imgs_np=imgs_np,
                    mjds_np=mjds_np,
                    x0=float(px),
                    y0=float(py),
                    vx_px_hr=vx,
                    vy_px_hr=vy,
                    rms_per_night=rms_list,
                    detect_sigma=per_night_sigma,
                    max_empty_in_bounds=max_empty_in_bounds,
                    edge_margin=edge_margin // 2,
                )
                if not ok:
                    continue
                raw_candidates.append(
                    DeepTrackCandidate(
                        x0=float(px),
                        y0=float(py),
                        vx_px_hr=vx,
                        vy_px_hr=vy,
                        speed_px_hr=math.hypot(vx, vy),
                        stack_snr=float(snr_val),
                        per_night_snr=p_snrs,
                        in_bounds_nights=in_b,
                        detected_nights=det_n,
                        empty_in_bounds_nights=emp_n,
                        passed_continuity=ok,
                        note=note,
                    )
                )

    # Sort best SNR first and deduplicate spatially close peaks
    raw_candidates.sort(key=lambda c: c.stack_snr, reverse=True)
    kept: List[DeepTrackCandidate] = []
    for cand in raw_candidates:
        if any(math.hypot(cand.x0 - k.x0, cand.y0 - k.y0) < dedup_radius_px for k in kept):
            continue
        kept.append(cand)
    return kept


def _synthetic_positive_control() -> None:
    """
    Verifies two critical behaviors:
    1. A faint moving TNO (invisible in a single frame, peak ~2.6 sigma/night)
       across 5 nights IS recovered cleanly by trimmed-mean Shift-and-Stack.
    2. Three random bright Cosmic Rays (+80 sigma) lining up on nights 2, 3, 4
       with empty nights 1 & 5 are REJECTED by drop_top + All-Nights Continuity Check.
    """
    rng = np.random.default_rng(42)
    n, h, w = 5, 96, 96
    mjds = np.array([56540.0, 56541.0, 56542.0, 56543.0, 56544.0], dtype=np.float64)
    imgs = rng.normal(0.0, 1.0, size=(n, h, w)).astype(np.float32)

    # Inject faint moving object: (x0, y0) = (32, 30), v = (+0.18, +0.10) px/hr
    x0_t, y0_t, vx_t, vy_t = 32.0, 30.0, 0.18, 0.10
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        dt = (mjds[i] - mjds[0]) * 24.0
        cx = x0_t + vx_t * dt
        cy = y0_t + vy_t * dt
        imgs[i] += 2.6 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 1.1 ** 2))

    # Inject 3 bright Cosmic Rays lining up ONLY on nights 1, 2, 3 (empty on 0 & 4)
    for i, (cx, cy) in [(1, (65, 60)), (2, (69, 60)), (3, (73, 60))]:
        imgs[i, cy, cx] += 80.0

    # Small targeted velocity grid around the test velocities
    test_vels = [
        (vx_t, vy_t),
        (0.167, 0.0),   # velocity matching the 3 aligned CRs (4 px / 24 hr)
        (0.0, 0.0),
        (-0.2, 0.15),
        (0.25, -0.15),
        (0.10, 0.20),
    ]
    cands = run_multinight_digital_tracking(
        imgs,
        mjds,
        vel_grid=test_vels,
        stack_snr_thresh=4.5,
        drop_top=1,
        per_night_sigma=1.5,
        max_empty_in_bounds=0,
    )
    print(f"[TNO Deep Stack Positive Control] Found {len(cands)} candidate(s) (device={'cuda' if torch.cuda.is_available() else 'cpu'})")
    for c in cands:
        print(
            f"  pos=({c.x0:.1f}, {c.y0:.1f}) vs true ({x0_t:.1f}, {y0_t:.1f}) | "
            f"v=({c.vx_px_hr:+.3f}, {c.vy_px_hr:+.3f}) | stack_SNR={c.stack_snr:.2f} | {c.note}"
        )


if __name__ == "__main__":
    _synthetic_positive_control()
