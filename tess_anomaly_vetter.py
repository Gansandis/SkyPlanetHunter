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

def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, in_r, s = [], False, 0
    for i, v in enumerate(mask):
        if v and not in_r:
            s, in_r = i, True
        elif not v and in_r:
            out.append((s, i)); in_r = False
    if in_r:
        out.append((s, len(mask)))
    return out

def detect_optical_anomalies(time, flux, bright_sigma=4.0, dip_sigma=5.0, min_bright_pts=3, min_dip_pts=5, asym_thresh=0.35) -> List[OpticalAnomaly]:
    t, f = np.asarray(time, dtype=float), np.asarray(flux, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]
    if t.size < 20:
        return []
    med = float(np.median(f))
    sig = max(float(np.median(np.abs(f - med))) * 1.4826, 1e-6)
    z = (f - med) / sig
    out: List[OpticalAnomaly] = []
    for s, e in _runs(z >= bright_sigma):
        if e - s < min_bright_pts:
            continue
        seg = z[s:e]; pk = int(np.argmax(seg))
        ln, rn = max(pk, 1), max((e - s) - 1 - pk, 1)
        asym = (rn - ln) / max(ln + rn, 1)
        kind = "⚠️ [Stellar Flare / Outburst?]" if asym >= 0.30 else "⚠️ [Unusual Brightening / Microlensing?]"
        out.append(OpticalAnomaly(kind, float(t[s + pk]), float(seg[pk]), e - s, float(asym)))
    for s, e in _runs(z <= -dip_sigma):
        if e - s < min_dip_pts:
            continue
        seg = z[s:e]; pk = int(np.argmin(seg))
        la, ra = float(np.sum(-seg[:pk + 1])), float(np.sum(-seg[pk:]))
        asym = abs(ra - la) / max(la + ra, 1e-6)
        if asym >= asym_thresh:
            out.append(OpticalAnomaly("⚠️ [Deep Asymmetric Dip / Debris?]", float(t[s + pk]), float(seg[pk]), e - s, float(asym)))
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(9)
    t = np.linspace(0.0, 27.0, 1500)
    f = 1.0 + rng.normal(0.0, 0.001, size=t.size)
    f[200] += 0.025
    f += 0.012 * np.exp(-((t - 7.0) ** 2) / (2.0 * 0.12 ** 2))
    fl = (t >= 14.0) & (t < 14.6); f[fl] += 0.018 * np.exp(-(t[fl] - 14.0) / 0.10)
    dp = (t >= 21.0) & (t < 21.8); f[dp] -= 0.015 * np.exp(-(t[dp] - 21.0) / 0.20)
    anoms = detect_optical_anomalies(t, f)
    print(f"[TESS Anomaly] Detected: {len(anoms)}")
    for a in anoms:
        print(f"  t={a.peak_time:.2f}d peak={a.peak_sigma:+.2f}s pts={a.duration_pts} {a.kind}")
