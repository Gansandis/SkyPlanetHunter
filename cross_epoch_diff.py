from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

try:
    from scipy.ndimage import gaussian_filter
except Exception:
    gaussian_filter = None

@dataclass
class EpochChange:
    kind: str
    x_new: float
    y_new: float
    snr: float
    x_old: Optional[float] = None
    y_old: Optional[float] = None
    shift_px: float = 0.0

def _bg_norm(img: np.ndarray) -> Tuple[np.ndarray, float, float]:
    arr = np.asarray(img, dtype=np.float32)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return np.zeros_like(arr), 0.0, 1.0
    med = float(np.median(fin))
    sig = max(float(np.median(np.abs(fin - med))) * 1.4826, 1e-6)
    return (arr - med) / sig, med, sig

def _match_flux_scale(old_norm: np.ndarray, new_norm: np.ndarray) -> float:
    ok = np.isfinite(old_norm) & np.isfinite(new_norm) & (old_norm > 5.0) & (new_norm > 5.0)
    if np.sum(ok) < 10:
        return 1.0
    return float(np.clip(np.median(new_norm[ok] / np.maximum(old_norm[ok], 1e-6)), 0.25, 4.0))

def _find_peaks(img: np.ndarray, thresh: float, min_dist: int = 5, max_peaks: int = 20) -> List[Tuple[int, int, float]]:
    work = np.where(np.isfinite(img), img, -np.inf).copy()
    h, w = work.shape
    peaks: List[Tuple[int, int, float]] = []
    for _ in range(max_peaks):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if not math.isfinite(val) or val < thresh:
            break
        py, px = divmod(idx, w)
        peaks.append((px, py, val))
        work[max(0, py - min_dist):min(h, py + min_dist + 1), max(0, px - min_dist):min(w, px + min_dist + 1)] = -np.inf
    return peaks

def compare_epochs(old_img: np.ndarray, new_img: np.ndarray, snr_thresh: float = 5.5, max_move_px: float = 12.0, psf_smooth_sigma: float = 0.0, edge_margin: int = 6) -> Tuple[List[EpochChange], np.ndarray]:
    old_n, _, _ = _bg_norm(old_img)
    new_n, _, _ = _bg_norm(new_img)
    if psf_smooth_sigma > 0.0 and gaussian_filter is not None:
        old_n = gaussian_filter(np.nan_to_num(old_n, nan=0.0), sigma=psf_smooth_sigma)
        new_n = gaussian_filter(np.nan_to_num(new_n, nan=0.0), sigma=psf_smooth_sigma)
    diff_n, _, _ = _bg_norm(new_n - _match_flux_scale(old_n, new_n) * old_n)
    if edge_margin > 0:
        diff_n[:edge_margin, :] = np.nan; diff_n[-edge_margin:, :] = np.nan
        diff_n[:, :edge_margin] = np.nan; diff_n[:, -edge_margin:] = np.nan
    pos_peaks = _find_peaks(diff_n, snr_thresh)
    neg_peaks = _find_peaks(-diff_n, snr_thresh)
    used_neg, changes = set(), []
    for px, py, psnr in pos_peaks:
        best_j, best_d = None, max_move_px + 1e-6
        for j, (nx, ny, _) in enumerate(neg_peaks):
            if j in used_neg:
                continue
            d = math.hypot(px - nx, py - ny)
            if 1.0 <= d < best_d:
                best_d, best_j = d, j
        if best_j is not None:
            used_neg.add(best_j)
            nx, ny, _ = neg_peaks[best_j]
            changes.append(EpochChange("MOVED (DIPOLE)", float(px), float(py), float(psnr), float(nx), float(ny), float(best_d)))
        else:
            changes.append(EpochChange("NEW / TRANSIENT", float(px), float(py), float(psnr)))
    for j, (nx, ny, nsnr) in enumerate(neg_peaks):
        if j not in used_neg:
            changes.append(EpochChange("VANISHED / DIMMED", float(nx), float(ny), float(nsnr), float(nx), float(ny), 0.0))
    changes.sort(key=lambda c: c.snr, reverse=True)
    return changes, diff_n

def _synthetic_positive_control() -> None:
    rng = np.random.default_rng(2026)
    h, w = 110, 110
    yy, xx = np.mgrid[0:h, 0:w]
    old_img = rng.normal(100.0, 1.0, size=(h, w)).astype(np.float32)
    new_img = rng.normal(200.0, 1.5, size=(h, w)).astype(np.float32)
    for _ in range(35):
        sx, sy, amp = float(rng.uniform(10, w-10)), float(rng.uniform(10, h-10)), float(rng.uniform(10, 40))
        psf = np.exp(-((xx - sx)**2 + (yy - sy)**2) / (2.0 * 1.2**2))
        old_img += amp * psf; new_img += (amp * 1.6) * psf
    old_img += 14.0 * np.exp(-((xx - 40.0)**2 + (yy - 42.0)**2) / (2.0 * 1.2**2))
    new_img += 22.0 * np.exp(-((xx - 46.0)**2 + (yy - 45.0)**2) / (2.0 * 1.2**2))
    new_img += 25.0 * np.exp(-((xx - 78.0)**2 + (yy - 28.0)**2) / (2.0 * 1.2**2))
    old_img += 18.0 * np.exp(-((xx - 24.0)**2 + (yy - 80.0)**2) / (2.0 * 1.2**2))
    changes, _ = compare_epochs(old_img, new_img)
    print(f"[Cross-Epoch Diff Positive Control] Found {len(changes)} change(s):")
    for c in changes:
        print(f"  {c.kind:18s} pos=({c.x_new:.0f},{c.y_new:.0f}) shift={c.shift_px:.1f}px | SNR={c.snr:.2f}")

if __name__ == "__main__":
    _synthetic_positive_control()
