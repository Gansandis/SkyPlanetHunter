from __future__ import annotations

import importlib
import json
import os
import re
import time
from urllib.parse import urljoin

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REQ = importlib.import_module("requests")

STATE_PATH = "seti_state.json"
MAX_MB = 250.0
SNR_THRESH = 10.0
SETI_TOPIC_ID = int(os.environ.get("TG_TOPIC_SETI", "6"))

# Open Breakthrough Listen archive index URLs (real .h5 files)
SEED_INDICES = [
    "http://" + "blpd14.ssl.berkeley.edu/voyager_2020/single_coarse_channel/",
]
BL_API_URL = "http://" + "seti.berkeley.edu/opendata/api/query-files"
BL_TARGETS = ["PROXCEN"]
FALLBACK_H5 = [
    "http://" + "blpd14.ssl.berkeley.edu/voyager_2020/single_coarse_channel/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5",
    "http://" + "blpd14.ssl.berkeley.edu/voyager_2020/single_coarse_channel/single_coarse_guppi_59046_80354_DIAG_VOYAGER-1_0012.rawspec.0000.h5",
]


def _load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"scanned": [], "skipped": [], "total_hits": 0, "last_file": ""}


def _save_state(st: dict) -> None:
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def _discover_h5_urls() -> list[str]:
    urls = []
    for base in SEED_INDICES:
        try:
            r = getattr(_REQ, "get")(base, timeout=15)
            print(f"[SETI INDEX] {base} -> HTTP {r.status_code} ({len(r.text)} bytes)")
            if r.status_code != 200:
                continue
            for m in re.findall(r"href=[\"']([^\"']+\.h5)[\"']", r.text, flags=re.IGNORECASE):
                u = urljoin(base, m)
                if u not in urls:
                    urls.append(u)
        except Exception as e:
            print(f"[SETI INDEX ERR] {base}: {e}")
    # Breakthrough Listen Open Data API (nearby targets, <= MAX_MB, smallest first)
    for tgt in BL_TARGETS:
        try:
            r = getattr(_REQ, "get")(BL_API_URL, params={"target": tgt}, timeout=30)
            print(f"[SETI BL-API] {tgt} -> HTTP {r.status_code} ({len(r.content):,} bytes)")
            if r.status_code != 200:
                continue
            data = r.json()
            items = data.get("data", data.get("files", [])) if isinstance(data, dict) else data
            cands = []
            for x in items:
                if not isinstance(x, dict):
                    continue
                u = str(x.get("url") or "").strip()
                ft = str(x.get("file_type") or "")
                sz_mb = float(x.get("size") or 0) / (1024 * 1024)
                if (ft == "HDF5" or u.lower().endswith(".h5")) and u.startswith("http") and 0 < sz_mb <= MAX_MB:
                    cands.append((sz_mb, u))
            cands.sort(key=lambda t: t[0])
            print(f"[SETI BL-API] {tgt} eligible <= {MAX_MB:.0f} MB: {len(cands)}")
            for _, u in cands[:250]:
                if u not in urls:
                    urls.append(u)
        except Exception as e:
            print(f"[SETI BL-API ERR] {tgt}: {e}")
    if not urls:
        urls = list(FALLBACK_H5)
    return urls


def _download_h5(url: str, out_path: str) -> float:
    with getattr(_REQ, "get")(url, stream=True, timeout=90) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        cl = r.headers.get("Content-Length")
        if cl and (int(cl) / (1024 * 1024)) > MAX_MB:
            raise RuntimeError(f"File too large: {int(cl)/(1024*1024):.1f} MB")
        nbytes = 0
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                nbytes += len(chunk)
                if (nbytes / (1024 * 1024)) > MAX_MB:
                    raise RuntimeError(f"Exceeded {MAX_MB:.0f} MB limit")
                f.write(chunk)
    return nbytes / (1024 * 1024)


def _scan_h5_dedoppler(h5_path: str):
    import hdf5plugin  # noqa: F401
    import h5py

    with h5py.File(h5_path, "r") as hf:
        dset = hf["data"]
        attrs = dict(dset.attrs)
        raw = np.asarray(dset[:], dtype=np.float32)

    if raw.ndim == 3:
        wf = raw[:, 0, :]
    elif raw.ndim == 2:
        wf = raw
    else:
        raise ValueError(f"Unexpected shape: {raw.shape}")

    n_t, n_f = wf.shape
    fch1 = float(attrs.get("fch1", 0.0))
    foff = float(attrs.get("foff", 0.0))
    tsamp = float(attrs.get("tsamp", 1.0))
    src = attrs.get("source_name", os.path.basename(h5_path))
    if isinstance(src, bytes):
        src = src.decode("utf-8", errors="ignore")

    # Robust per-frame normalization
    med = np.median(wf, axis=1, keepdims=True)
    mad = np.median(np.abs(wf - med), axis=1, keepdims=True) * 1.4826
    sig = np.maximum(mad, 1e-6)
    wn = (wf - med) / sig

    # Mask center DC-spike (+-5 bins)
    mid = n_f // 2
    wn[:, max(0, mid - 5):min(n_f, mid + 6)] = 0.0

    # Drift search in Hz/s (skip |drift| < 0.05 Hz/s)
    total_s = max(tsamp * (n_t - 1), 1e-6)
    df_hz = abs(foff) * 1e6 if foff != 0 else 1.0
    max_shift_bins = min(64, max(4, int(round(4.0 * total_s / df_hz))))

    best_snr = np.full(n_f, -1e9, dtype=np.float32)
    best_drift = np.zeros(n_f, dtype=np.float32)
    idx_base = np.arange(n_f)

    for sh_end in range(-max_shift_bins, max_shift_bins + 1):
        drift_hz_s = (sh_end * df_hz) / total_s
        if abs(drift_hz_s) < 0.05:
            continue
        acc = np.zeros(n_f, dtype=np.float32)
        for ti in range(n_t):
            sh = int(round(sh_end * (ti / max(n_t - 1, 1))))
            if sh == 0:
                acc += wn[ti]
            else:
                acc += np.roll(wn[ti], -sh)
        snr = acc / np.sqrt(float(n_t))
        upd = snr > best_snr
        best_snr[upd] = snr[upd]
        best_drift[upd] = drift_hz_s

    cand_idx = np.where(best_snr >= SNR_THRESH)[0]
    order = cand_idx[np.argsort(-best_snr[cand_idx])]
    hits = []
    seen_bins = []
    for bi in order:
        bi_int = int(bi)
        if any(abs(bi_int - s) <= 10 for s in seen_bins):
            continue
        seen_bins.append(bi_int)
        freq_mhz = fch1 + bi_int * foff
        hits.append({
            "bin": bi_int,
            "freq_mhz": round(float(freq_mhz), 6),
            "drift_hz_s": round(float(best_drift[bi_int]), 3),
            "snr": round(float(best_snr[bi_int]), 1),
        })
        if len(hits) >= 5:
            break

    meta = {"source": src, "n_t": n_t, "n_f": n_f, "fch1": fch1, "foff": foff, "tsamp": tsamp}
    return hits, meta, wn


def _render_waterfall(wn: np.ndarray, meta: dict, hit: dict, out_path: str) -> None:
    n_t, n_f = wn.shape
    b0 = int(hit["bin"])
    hw = 64
    x1, x2 = max(0, b0 - hw), min(n_f, b0 + hw)
    sub = wn[:, x1:x2]
    f_start = meta["fch1"] + x1 * meta["foff"]
    f_end = meta["fch1"] + x2 * meta["foff"]
    dur_s = meta["tsamp"] * n_t
    fig, ax = plt.subplots(figsize=(6.8, 3.6), facecolor="white")
    vmax = float(np.percentile(sub, 99.5))
    vmin = float(np.percentile(sub, 5.0))
    ax.imshow(
        sub, aspect="auto", origin="lower", cmap="gray_r",
        extent=[f_start, f_end, 0, dur_s],
        vmin=vmin, vmax=max(vmax, vmin + 1e-3),
    )
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Time (s)")
    ax.set_title(
        f"SETI {meta['source']} | SNR={hit['snr']:.1f}s | {hit['freq_mhz']:.6f} MHz | drift={hit['drift_hz_s']:+.2f} Hz/s",
        fontsize=9.5, fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _send_tg_photo(png_path: str, caption: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        print("[TG SETI] Missing token/chat_id, skip send")
        return
    url = "https://" + f"api.telegram.org/bot{token}/sendPhoto"
    with open(png_path, "rb") as pf:
        r = getattr(_REQ, "post")(
            url,
            data={"chat_id": chat_id, "message_thread_id": SETI_TOPIC_ID, "caption": caption[:1000]},
            files={"photo": pf},
            timeout=20,
        )
    print(f"[TG SETI] HTTP {r.status_code}")


def main():
    st = _load_state()
    scanned = set(st.get("scanned", []))
    skipped = set(st.get("skipped", []))
    urls = _discover_h5_urls()
    pending = [u for u in urls if u not in scanned and u not in skipped]
    print(f"[SETI 24/7] discovered={len(urls)} | scanned={len(scanned)} | pending={len(pending)}")
    if not pending:
        print("[SETI 24/7] No new .h5 files to scan right now.")
        return

    target = pending[0]
    tmp_h5 = "/tmp/seti_current.h5"
    t0 = time.time()
    try:
        mb = _download_h5(target, tmp_h5)
        hits, meta, wn = _scan_h5_dedoppler(tmp_h5)
        el = time.time() - t0
        print(f"[SETI 24/7] {meta['source']} ({mb:.1f} MB, {el:.1f}s) | hits(>={SNR_THRESH}s)={len(hits)}")
        st["scanned"].append(target)
        st["last_file"] = os.path.basename(target)
        st["total_hits"] = int(st.get("total_hits", 0)) + len(hits)
        _save_state(st)

        if hits:
            top = hits[0]
            out_png = "/tmp/seti_top_hit.png"
            _render_waterfall(wn, meta, top, out_png)
            lines = [
                f"📡 ผลสแกน SETI 24/7 (CPU): {meta['source']}",
                f"• ไฟล์: {os.path.basename(target)} ({mb:.1f} MB)",
                f"• ขนาด: {meta['n_t']} เวลา × {meta['n_f']:,} ช่องความถี่",
                f"• ข้าม: ±5 ช่องกลาง + |drift| < 0.05 Hz/s",
                f"• พบสัญญาณเลื่อนความถี่ (≥{SNR_THRESH:.0f}σ): {len(hits)} จุด",
            ]
            for k, h in enumerate(hits[:3], 1):
                lines.append(f"{k}) SNR={h['snr']:.1f}σ | {h['freq_mhz']:.6f} MHz | drift={h['drift_hz_s']:+.2f} Hz/s")
            _send_tg_photo(out_png, "\n".join(lines))
    except Exception as e:
        print(f"[SETI 24/7 SKIP] {target}: {e}")
        st.setdefault("skipped", []).append(target)
        _save_state(st)
    finally:
        if os.path.isfile(tmp_h5):
            os.remove(tmp_h5)


if __name__ == "__main__":
    main()
