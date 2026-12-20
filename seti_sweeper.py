from __future__ import annotations

import datetime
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
HITS_LEDGER_PATH = "seti_hits.jsonl"
MAX_MB = 250.0
SNR_THRESH = 10.0
OFF_RFI_THRESH = 4.0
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

_PARKES_RE = re.compile(r"^(?P<tel>[A-Za-z0-9]+)_(?P<mjd>\d+)_(?P<sec>\d+)_(?P<tgt>[A-Za-z0-9\-]+)_(?P<mode>[SR])_(?P<res>[A-Za-z0-9]+)\.h5$")


def _parse_cadence_meta(url: str) -> dict | None:
    bn = os.path.basename(url)
    m = _PARKES_RE.match(bn)
    if not m:
        return None
    return {
        "bn": bn,
        "tel": m.group("tel"),
        "mjd": int(m.group("mjd")),
        "sec": int(m.group("sec")),
        "tgt": m.group("tgt").upper(),
        "mode": m.group("mode").upper(),  # 'S' = ON-source, 'R' = OFF-reference
        "res": m.group("res"),
    }


def _load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
                st.setdefault("scanned", [])
                st.setdefault("skipped", [])
                st.setdefault("total_hits", 0)
                st.setdefault("total_on_only", 0)
                st.setdefault("last_file", "")
                return st
        except Exception:
            pass
    return {"scanned": [], "skipped": [], "total_hits": 0, "total_on_only": 0, "last_file": ""}


def _save_state(st: dict) -> None:
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def _discover_h5_urls() -> tuple[list[str], list[str]]:
    """Return (on_or_single_urls, off_reference_urls)."""
    all_urls: list[str] = []
    for base in SEED_INDICES:
        try:
            r = getattr(_REQ, "get")(base, timeout=15)
            print(f"[SETI INDEX] {base} -> HTTP {r.status_code} ({len(r.text)} bytes)")
            if r.status_code != 200:
                continue
            for m in re.findall(r"href=[\"']([^\"']+\.h5)[\"']", r.text, flags=re.IGNORECASE):
                u = urljoin(base, m)
                if u not in all_urls:
                    all_urls.append(u)
        except Exception as e:
            print(f"[SETI INDEX ERR] {base}: {e}")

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
                    meta = _parse_cadence_meta(u)
                    sort_key = (meta["mjd"], meta["sec"]) if meta else (999999, int(sz_mb * 100))
                    cands.append((sort_key, sz_mb, u))
            cands.sort(key=lambda t: t[0])
            print(f"[SETI BL-API] {tgt} eligible <= {MAX_MB:.0f} MB: {len(cands)}")
            for _, _, u in cands[:400]:
                if u not in all_urls:
                    all_urls.append(u)
        except Exception as e:
            print(f"[SETI BL-API ERR] {tgt}: {e}")

    if not all_urls:
        all_urls = list(FALLBACK_H5)

    on_urls, off_urls = [], []
    for u in all_urls:
        meta = _parse_cadence_meta(u)
        if meta and meta["mode"] == "R":
            off_urls.append(u)
        else:
            on_urls.append(u)
    return on_urls, off_urls


def _find_best_off_partner(on_url: str, off_urls: list[str]) -> str | None:
    """Match an ON (_S_) observation with its closest same-MJD OFF (_R_) reference observation."""
    m_on = _parse_cadence_meta(on_url)
    if not m_on or m_on["mode"] != "S":
        return None
    best = None
    for u in off_urls:
        m_off = _parse_cadence_meta(u)
        if not m_off:
            continue
        if m_off["tel"] == m_on["tel"] and m_off["tgt"] == m_on["tgt"] and m_off["res"] == m_on["res"] and m_off["mjd"] == m_on["mjd"]:
            dt = abs(m_off["sec"] - m_on["sec"])
            if best is None or dt < best[0]:
                best = (dt, u)
    return best[1] if best is not None else None


def _download_h5(url: str, out_path: str) -> float:
    with getattr(_REQ, "get")(url, stream=True, timeout=120) as r:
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


def _normalize_waterfall(wf: np.ndarray) -> np.ndarray:
    """
    Normalize waterfall while preserving narrowband drifting signals:
    - Multi-coarse-channel stitched spectra (e.g. Parkes mid.h5 where n_f = N * 1024):
      1) Mask PFB FFT DC spike at (bin % 1024 == 512 +- 2) and coarse edges (0..1, 1022..1023)
      2) Normalize in 128-bin local spectral blocks per frame to remove broadband 770 MHz passband ripple
    - Single-coarse-channel spectra (e.g. Voyager-1 GBT):
      Row-wise median/MAD + mask center DC spike (+-5 bins).
    """
    n_t, n_f = wf.shape
    if n_f >= 2048 and (n_f % 1024 == 0):
        work = wf.copy()
        n_coarse = n_f // 1024
        coarse = work.reshape(n_t, n_coarse, 1024)
        c_med = np.median(coarse, axis=2, keepdims=True)
        # Mask PFB coarse-channel center DC spike (bin 512 +- 2) and coarse filter edges
        dc_bins = [0, 1, 510, 511, 512, 513, 514, 1022, 1023]
        coarse[:, :, dc_bins] = c_med
        # 128-bin local spectral median/MAD flattening
        blocks = work.reshape(n_t, n_f // 128, 128)
        b_med = np.median(blocks, axis=2, keepdims=True)
        b_mad = np.median(np.abs(blocks - b_med), axis=2, keepdims=True) * 1.4826
        wn = ((blocks - b_med) / np.maximum(b_mad, 1e-6)).reshape(n_t, n_f)
        # Zero out the masked PFB DC positions cleanly so they cannot trigger false hits
        wn_coarse = wn.reshape(n_t, n_coarse, 1024)
        wn_coarse[:, :, dc_bins] = 0.0
        return wn.astype(np.float32)

    med = np.median(wf, axis=1, keepdims=True)
    mad = np.median(np.abs(wf - med), axis=1, keepdims=True) * 1.4826
    wn = ((wf - med) / np.maximum(mad, 1e-6)).astype(np.float32)
    mid = n_f // 2
    wn[:, max(0, mid - 5):min(n_f, mid + 6)] = 0.0
    return wn


def _load_and_dedoppler(h5_path: str):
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

    wn = _normalize_waterfall(wf)
    zero_snr = (np.sum(wn, axis=0) / np.sqrt(float(n_t))).astype(np.float32)

    total_s = max(tsamp * (n_t - 1), 1e-6)
    df_hz = abs(foff) * 1e6 if foff != 0 else 1.0
    max_shift_bins = min(64, max(4, int(round(4.0 * total_s / df_hz))))

    best_snr = np.full(n_f, -1e9, dtype=np.float32)
    best_drift = np.zeros(n_f, dtype=np.float32)
    t_frac = np.arange(n_t, dtype=np.float32) / max(n_t - 1, 1)

    for sh_end in range(-max_shift_bins, max_shift_bins + 1):
        drift_hz_s = (sh_end * df_hz) / total_s
        if abs(drift_hz_s) < 0.05:
            continue
        shifts = np.rint(sh_end * t_frac).astype(np.int32)
        acc = np.zeros(n_f, dtype=np.float32)
        for ti in range(n_t):
            sh = int(shifts[ti])
            if sh == 0:
                acc += wn[ti]
            else:
                acc += np.roll(wn[ti], -sh)
        snr = acc / np.sqrt(float(n_t))
        upd = snr > best_snr
        best_snr[upd] = snr[upd]
        best_drift[upd] = drift_hz_s

    meta = {"source": src, "n_t": n_t, "n_f": n_f, "fch1": fch1, "foff": foff, "tsamp": tsamp}
    return best_snr, best_drift, zero_snr, meta, wn


def _extract_and_vet_hits(
    best_snr: np.ndarray,
    best_drift: np.ndarray,
    zero_snr: np.ndarray,
    meta: dict,
    off_pack: tuple | None = None,
    max_hits: int = 20,
) -> list[dict]:
    """
    DISCOVER, never silently skip:
    Extracts top frequency clusters >= SNR_THRESH and tags every single one against OFF (_R_) if available.
    """
    cand_idx = np.where(best_snr >= SNR_THRESH)[0]
    order = cand_idx[np.argsort(-best_snr[cand_idx])]
    hits = []
    seen_bins = []

    off_best_snr, off_zero_snr, off_meta = (off_pack[0], off_pack[2], off_pack[3]) if off_pack else (None, None, None)

    for bi in order:
        bi_int = int(bi)
        if any(abs(bi_int - s) <= 12 for s in seen_bins):
            continue
        seen_bins.append(bi_int)
        freq_mhz = meta["fch1"] + bi_int * meta["foff"]
        on_s = float(best_snr[bi_int])
        on_z = float(zero_snr[bi_int])
        dr = float(best_drift[bi_int])

        off_s = None
        off_z = None
        if off_best_snr is not None and off_meta is not None and off_meta["foff"] != 0:
            b_off = int(round((freq_mhz - off_meta["fch1"]) / off_meta["foff"]))
            lo = max(0, b_off - 18)
            hi = min(off_meta["n_f"], b_off + 19)
            if lo < hi:
                off_s = round(float(np.max(off_best_snr[lo:hi])), 1)
                off_z = round(float(np.max(off_zero_snr[lo:hi])), 1)

        if off_s is None:
            vet_tag = "SINGLE_BEAM_NO_OFF"
        else:
            off_pk = max(off_s, off_z if off_z is not None else -999.0)
            if off_pk < OFF_RFI_THRESH:
                if on_z > on_s * 1.15:
                    vet_tag = "ON_ONLY_ZERO_DRIFT"
                else:
                    vet_tag = "ON_ONLY_CANDIDATE"
            elif off_pk < 0.45 * on_s:
                vet_tag = "ATTENUATED_IN_OFF"
            else:
                vet_tag = "RFI_IN_OFF"

        hits.append({
            "bin": bi_int,
            "freq_mhz": round(float(freq_mhz), 6),
            "drift_hz_s": round(dr, 3),
            "snr": round(on_s, 1),
            "zero_snr": round(on_z, 1),
            "off_snr": off_s,
            "off_zero_snr": off_z,
            "vet_tag": vet_tag,
        })
        if len(hits) >= max(500, max_hits):
            break

    # Prioritize ON_ONLY_CANDIDATE first BEFORE slicing to max_hits so weaker ON-only signals are never buried by RFI!
    priority = {
        "ON_ONLY_CANDIDATE": 0,
        "ON_ONLY_ZERO_DRIFT": 1,
        "ATTENUATED_IN_OFF": 2,
        "SINGLE_BEAM_NO_OFF": 3,
        "RFI_IN_OFF": 4,
    }
    hits.sort(key=lambda h: (priority.get(h["vet_tag"], 9), -h["snr"]))
    on_only_all = [h for h in hits if h["vet_tag"] == "ON_ONLY_CANDIDATE"]
    if len(on_only_all) > max_hits:
        return on_only_all
    return hits[:max_hits]


def _render_waterfall(
    wn_on: np.ndarray,
    meta_on: dict,
    hit: dict,
    out_path: str,
    wn_off: np.ndarray | None = None,
    meta_off: dict | None = None,
) -> None:
    n_t, n_f = wn_on.shape
    b0 = int(hit["bin"])
    hw = 64
    x1, x2 = max(0, b0 - hw), min(n_f, b0 + hw)
    sub_on = wn_on[:, x1:x2]
    f_start = meta_on["fch1"] + x1 * meta_on["foff"]
    f_end = meta_on["fch1"] + x2 * meta_on["foff"]
    dur_s = meta_on["tsamp"] * n_t

    vmax = float(np.percentile(sub_on, 99.5))
    vmin = float(np.percentile(sub_on, 5.0))
    vmax = max(vmax, vmin + 1e-3)

    if wn_off is not None and meta_off is not None and meta_off["foff"] != 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), facecolor="white", sharey=True)
        ax1.imshow(sub_on, aspect="auto", origin="lower", cmap="gray_r", extent=[f_start, f_end, 0, dur_s], vmin=vmin, vmax=vmax)
        ax1.set_title(f"ON ({meta_on['source']}) | SNR={hit['snr']:.1f}σ", fontsize=9.5, fontweight="bold")
        ax1.set_xlabel("Frequency (MHz)")
        ax1.set_ylabel("Time (s)")

        b_off = int(round((hit["freq_mhz"] - meta_off["fch1"]) / meta_off["foff"]))
        ox1, ox2 = max(0, b_off - hw), min(meta_off["n_f"], b_off + hw)
        sub_off = wn_off[:, ox1:ox2]
        of_start = meta_off["fch1"] + ox1 * meta_off["foff"]
        of_end = meta_off["fch1"] + ox2 * meta_off["foff"]
        ax2.imshow(sub_off, aspect="auto", origin="lower", cmap="gray_r", extent=[of_start, of_end, 0, dur_s], vmin=vmin, vmax=vmax)
        off_lbl = f"{hit['off_snr']:.1f}σ" if hit.get("off_snr") is not None else "N/A"
        ax2.set_title(f"OFF ({meta_off['source']}) | max={off_lbl}", fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Frequency (MHz)")

        fig.suptitle(
            f"[{hit['vet_tag']}] {hit['freq_mhz']:.6f} MHz | drift={hit['drift_hz_s']:+.2f} Hz/s",
            fontsize=10.5, fontweight="bold",
        )
    else:
        fig, ax1 = plt.subplots(figsize=(6.8, 3.6), facecolor="white")
        ax1.imshow(sub_on, aspect="auto", origin="lower", cmap="gray_r", extent=[f_start, f_end, 0, dur_s], vmin=vmin, vmax=vmax)
        ax1.set_xlabel("Frequency (MHz)")
        ax1.set_ylabel("Time (s)")
        ax1.set_title(
            f"SETI {meta_on['source']} | SNR={hit['snr']:.1f}σ | {hit['freq_mhz']:.6f} MHz | drift={hit['drift_hz_s']:+.2f} Hz/s",
            fontsize=9.5, fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _append_hits_ledger(on_url: str, off_url: str | None, meta: dict, hits: list[dict]) -> None:
    ts_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    on_bn = os.path.basename(on_url)
    off_bn = os.path.basename(off_url) if off_url else None
    with open(HITS_LEDGER_PATH, "a", encoding="utf-8") as f:
        for h in hits:
            rec = {
                "ts_utc": ts_utc,
                "source": meta["source"],
                "on_file": on_bn,
                "off_file": off_bn,
                **h,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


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
    on_urls, off_urls = _discover_h5_urls()
    pending = [u for u in on_urls if u not in scanned and u not in skipped]
    print(f"[SETI 24/7] on_discovered={len(on_urls)} | off_pool={len(off_urls)} | scanned={len(scanned)} | pending_on={len(pending)}")
    if not pending:
        print("[SETI 24/7] No new ON/target .h5 files to scan right now.")
        return

    target = pending[0]
    off_partner = _find_best_off_partner(target, off_urls)
    tmp_on = "/tmp/seti_current_on.h5"
    tmp_off = "/tmp/seti_current_off.h5"
    t0 = time.time()
    try:
        mb_on = _download_h5(target, tmp_on)
        best_snr, best_drift, zero_snr, meta_on, wn_on = _load_and_dedoppler(tmp_on)

        off_pack = None
        mb_off = 0.0
        if off_partner:
            try:
                mb_off = _download_h5(off_partner, tmp_off)
                off_pack = _load_and_dedoppler(tmp_off)
            except Exception as e_off:
                print(f"[SETI OFF WARN] Could not load OFF partner {off_partner}: {e_off}")
                off_pack = None

        hits = _extract_and_vet_hits(best_snr, best_drift, zero_snr, meta_on, off_pack=off_pack, max_hits=20)
        n_on_only = sum(1 for h in hits if h["vet_tag"] == "ON_ONLY_CANDIDATE")
        n_atten = sum(1 for h in hits if h["vet_tag"] == "ATTENUATED_IN_OFF")
        n_rfi = sum(1 for h in hits if h["vet_tag"] == "RFI_IN_OFF")

        el = time.time() - t0
        print(
            f"[SETI 24/7] {meta_on['source']} ({mb_on:.1f}+{mb_off:.1f} MB, {el:.1f}s) | "
            f"hits={len(hits)} (ON_ONLY={n_on_only}, ATTEN={n_atten}, RFI={n_rfi})"
        )

        st["scanned"].append(target)
        if off_partner and off_pack is not None and off_partner not in scanned:
            st["scanned"].append(off_partner)
        st["last_file"] = os.path.basename(target)
        st["total_hits"] = int(st.get("total_hits", 0)) + len(hits)
        st["total_on_only"] = int(st.get("total_on_only", 0)) + n_on_only
        _save_state(st)

        if hits:
            _append_hits_ledger(target, off_partner if off_pack else None, meta_on, hits)
            top = hits[0]
            out_png = "/tmp/seti_top_hit.png"
            _render_waterfall(
                wn_on,
                meta_on,
                top,
                out_png,
                wn_off=off_pack[4] if off_pack else None,
                meta_off=off_pack[3] if off_pack else None,
            )
            hdr_icon = "🚨 [SETI ON-ONLY CANDIDATE!]" if n_on_only > 0 else "📡 ผลสแกน SETI 24/7 (ON vs OFF)"
            off_txt = os.path.basename(off_partner) if (off_partner and off_pack) else "ไม่มีไฟล์ OFF คู่เทียบ"
            lines = [
                f"{hdr_icon} {meta_on['source']}",
                f"• ON: {os.path.basename(target)} ({mb_on:.1f} MB)",
                f"• OFF: {off_txt}",
                f"• สรุป {len(hits)} จุด (เก็บครบลง seti_hits.jsonl): ON_ONLY={n_on_only} | ATTEN={n_atten} | RFI={n_rfi}",
            ]
            for k, h in enumerate(hits[:4], 1):
                off_s_txt = f", OFF={h['off_snr']:.1f}σ" if h.get("off_snr") is not None else ""
                lines.append(
                    f"{k}) [{h['vet_tag']}] {h['freq_mhz']:.6f} MHz | ON={h['snr']:.1f}σ{off_s_txt} | drift={h['drift_hz_s']:+.2f} Hz/s"
                )
            _send_tg_photo(out_png, "\n".join(lines))
    except Exception as e:
        print(f"[SETI 24/7 SKIP] {target}: {e}")
        st.setdefault("skipped", []).append(target)
        _save_state(st)
    finally:
        for p in (tmp_on, tmp_off):
            if os.path.isfile(p):
                os.remove(p)


if __name__ == "__main__":
    main()
