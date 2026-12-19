from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class OpticalAnomaly:
    kind: str
    peak_time: float
    peak_sigma: float
    duration_pts: int
    asymmetry: float = 0.0
    near_gap: bool = False
    gap_dist_days: float = 999.0

def _robust_baseline(flux: np.ndarray) -> Tuple[float, float]:
    fin = flux[np.isfinite(flux)]
    if fin.size == 0:
        return 1.0, 1e-6
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med))) * 1.4826
    return med, max(mad, 1e-6)

def _contiguous_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    in_run, start = False, 0
    for i, val in enumerate(mask):
        if val and not in_run:
            start, in_run = i, True
        elif not val and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(mask)))
    return runs

def _find_gap_edges(time_sorted: np.ndarray, min_gap_days: float = 0.25) -> np.ndarray:
    edges = [float(time_sorted[0]), float(time_sorted[-1])]
    for idx in np.where(np.diff(time_sorted) >= min_gap_days)[0]:
        edges.append(float(time_sorted[idx]))
        edges.append(float(time_sorted[idx + 1]))
    return np.asarray(edges, dtype=np.float64)

def detect_optical_anomalies(
    time: np.ndarray,
    flux: np.ndarray,
    bright_sigma: float = 4.0,
    dip_sigma: float = 5.0,
    min_bright_pts: int = 3,
    min_dip_pts: int = 5,
    asym_thresh: float = 0.35,
    gap_edge_days: float = 0.30,
    min_gap_days: float = 0.25,
) -> List[OpticalAnomaly]:
    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    if t.size < 20:
        return []
    order = np.argsort(t)
    t, f = t[order], f[order]
    gap_edges = _find_gap_edges(t, min_gap_days=min_gap_days)
    med, sig = _robust_baseline(f)
    z = (f - med) / sig
    out: List[OpticalAnomaly] = []

    def _tag_gap(kind: str, t_pk: float) -> Tuple[str, bool, float]:
        dist = float(np.min(np.abs(gap_edges - t_pk)))
        near = dist < gap_edge_days
        return (f"{kind} ⚠️ [Near Data Gap?]" if near else kind), near, dist

    for s, e in _contiguous_runs(z >= bright_sigma):
        n_pts = e - s
        if n_pts < min_bright_pts:
            continue
        seg_z = z[s:e]
        pk_local = int(np.argmax(seg_z))
        t_pk = float(t[s + pk_local])
        left_n, right_n = max(pk_local, 1), max(n_pts - 1 - pk_local, 1)
        asym = (right_n - left_n) / max(left_n + right_n, 1)
        base = "⚠️ [Stellar Flare / Outburst?]" if asym >= 0.30 else "⚠️ [Unusual Brightening / Microlensing?]"
        kind, near, dist = _tag_gap(base, t_pk)
        out.append(OpticalAnomaly(kind, t_pk, float(seg_z[pk_local]), n_pts, float(asym), near, dist))

    for s, e in _contiguous_runs(z <= -dip_sigma):
        n_pts = e - s
        if n_pts < min_dip_pts:
            continue
        seg_z = z[s:e]
        pk_local = int(np.argmin(seg_z))
        t_pk = float(t[s + pk_local])
        la = float(np.sum(-seg_z[:pk_local + 1]))
        ra = float(np.sum(-seg_z[pk_local:]))
        asym = abs(ra - la) / max(la + ra, 1e-6)
        if asym >= asym_thresh:
            kind, near, dist = _tag_gap("⚠️ [Deep Asymmetric Dip / Debris?]", t_pk)
            out.append(OpticalAnomaly(kind, t_pk, float(seg_z[pk_local]), n_pts, float(asym), near, dist))
    return out
