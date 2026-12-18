from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

@dataclass
class RadioCandidate:
    freq_idx0: int
    drift_bins_per_step: float
    on_snr: float
    off_snr: float
    verdict: str

def _robust_norm_rows(wf: np.ndarray) -> np.ndarray:
    arr = np.asarray(wf, dtype=np.float32)
    med = np.median(arr, axis=1, keepdims=True)
    sig = np.maximum(np.median(np.abs(arr - med), axis=1, keepdims=True) * 1.4826, 1e-6)
    return (arr - med) / sig

def _dedoppler_spectrum(wf_norm: np.ndarray, drift_bins_per_step: float) -> np.ndarray:
    t_len, f_len = wf_norm.shape
    shifted = np.full((t_len, f_len), np.nan, dtype=np.float32)
    for i in range(t_len):
        sh = int(round(i * drift_bins_per_step))
        if sh == 0:
            shifted[i] = wf_norm[i]
        elif 0 < sh < f_len:
            shifted[i, :f_len - sh] = wf_norm[i, sh:]
        elif -f_len < sh < 0:
            shifted[i, -sh:] = wf_norm[i, :f_len + sh]
    cnt = np.sum(np.isfinite(shifted), axis=0)
    spec = np.full(f_len, -1e9, dtype=np.float32)
    ok = cnt >= max(2, t_len // 2)
    spec[ok] = np.nansum(shifted, axis=0)[ok] / np.sqrt(cnt[ok])
    return spec

def search_dedoppler_on_off(on_wf, off_wf, drift_min=-3.0, drift_max=3.0, drift_step=0.25, on_snr_thresh=5.5, off_rfi_thresh=3.5, freq_dedup_bins=4, edge_margin=8) -> Tuple[List[RadioCandidate], List[RadioCandidate]]:
    on_n, off_n = _robust_norm_rows(on_wf), _robust_norm_rows(off_wf)
    f_len = on_n.shape[1]
    raw = []
    for d in np.arange(drift_min, drift_max + 1e-9, drift_step):
        d_f = float(d)
        on_s, off_s = _dedoppler_spectrum(on_n, d_f), _dedoppler_spectrum(off_n, d_f)
        if edge_margin > 0:
            on_s[:edge_margin] = on_s[-edge_margin:] = -1e9
        for idx in np.where(on_s >= on_snr_thresh)[0]:
            f0 = int(idx)
            o_val = float(np.max(off_s[max(0, f0 - 2):min(f_len, f0 + 3)]))
            verdict = "REJECT (RFI in OFF)" if o_val >= off_rfi_thresh else "ON-ONLY TECHNOSIGNATURE CANDIDATE"
            raw.append(RadioCandidate(f0, d_f, float(on_s[f0]), o_val, verdict))
    raw.sort(key=lambda c: c.on_snr, reverse=True)
    acc, rej, seen = [], [], []
    for c in raw:
        if any(abs(c.freq_idx0 - sf) <= freq_dedup_bins for sf in seen):
            continue
        seen.append(c.freq_idx0)
        (acc if c.verdict.startswith("ON-ONLY") else rej).append(c)
    return acc, rej

if __name__ == "__main__":
    rng = np.random.default_rng(123)
    t_len, f_len = 32, 280
    on_wf = rng.normal(0.0, 1.0, (t_len, f_len)).astype(np.float32)
    off_wf = rng.normal(0.0, 1.0, (t_len, f_len)).astype(np.float32)
    for i in range(t_len):
        on_wf[i, int(round(120 + i * 0.50))] += 2.0
        on_wf[i, 60] += 15.0; off_wf[i, 60] += 15.0
        fs = int(round(210 - i * 0.75))
        if 0 <= fs < f_len:
            on_wf[i, fs] += 12.0; off_wf[i, fs] += 12.0
    acc, rej = search_dedoppler_on_off(on_wf, off_wf)
    print(f"[SETI] Accepted: {len(acc)} | Rejected RFI: {len(rej)}")
    for c in acc:
        print(f"  PASS f0={c.freq_idx0} drift={c.drift_bins_per_step:+.2f} ON={c.on_snr:.2f} OFF={c.off_snr:.2f}")
