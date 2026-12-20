from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import importlib
import json
import os
import re
import time
from urllib.parse import urljoin

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REQ = importlib.import_module("requests")

STATE_PATH = "seti_state.json"
HITS_LEDGER_PATH = "seti_hits.jsonl"
MAX_MB = 250.0
SNR_THRESH = 10.0
OFF_RFI_THRESH = 5.0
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

_PARKES_RE = re.compile(
    r"^(?P<tel>[A-Za-z0-9]+)_(?P<mjd>\d+)_(?P<sec>\d+)_(?P<tgt>[A-Za-z0-9\-]+)_(?P<mode>[SR])_(?P<res>[A-Za-z0-9]+)\.h5$"
)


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


def _find_flanking_off_partners(on_url: str, off_urls: list[str]) -> list[str]:
    """
    Match an ON (_S_) observation with up to 2 flanking same-MJD OFF (_R_) observations:
    R_before (closest sec <= sec_on) and R_after (closest sec > sec_on),
    falling back to the 2 closest same-MJD OFFs when ON is at the start/end of a cadence.
    """
    m_on = _parse_cadence_meta(on_url)
    if not m_on or m_on["mode"] != "S":
        return []
    same_mjd = []
    for u in off_urls:
        m_off = _parse_cadence_meta(u)
        if not m_off:
            continue
        if (
            m_off["tel"] == m_on["tel"]
            and m_off["tgt"] == m_on["tgt"]
            and m_off["res"] == m_on["res"]
            and m_off["mjd"] == m_on["mjd"]
        ):
            same_mjd.append((m_off["sec"], u))
    if not same_mjd:
        return []

    before = [x for x in same_mjd if x[0] <= m_on["sec"]]
    after = [x for x in same_mjd if x[0] > m_on["sec"]]
    chosen: list[tuple[int, str]] = []
    if before:
        chosen.append(max(before, key=lambda x: x[0]))
    if after:
        chosen.append(min(after, key=lambda x: x[0]))
    if len(chosen) < 2:
        by_dist = sorted(same_mjd, key=lambda x: abs(x[0] - m_on["sec"]))
        for item in by_dist:
            if item not in chosen:
                chosen.append(item)
            if len(chosen) >= 2:
                break
    chosen.sort(key=lambda x: x[0])
    return [u for _, u in chosen]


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
        dc_bins = [0, 1, 510, 511, 512, 513, 514, 1022, 1023]
        coarse[:, :, dc_bins] = c_med
        # Divide out smooth 33-bin static PFB passband curvature while preserving 1-5 bin narrowband lines
        spec_med = np.median(work, axis=0)
        pad_s = np.pad(spec_med, (16, 16), mode="edge")
        smooth_pb = np.median(sliding_window_view(pad_s, 33), axis=1)
        work = work / np.maximum(smooth_pb[None, :], 1e-12)
        blocks = work.reshape(n_t, n_f // 128, 128)
        b_med = np.median(blocks, axis=2, keepdims=True)
        b_mad = np.median(np.abs(blocks - b_med), axis=2, keepdims=True) * 1.4826
        wn = ((blocks - b_med) / np.maximum(b_mad, 1e-6)).reshape(n_t, n_f)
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


def _count_comb_neighbors(best_snr: np.ndarray, center_bin: int, min_sep: int = 10, window: int = 65, thresh: float = 8.0) -> int:
    """Count distinct neighbor peaks (>= thresh) around center_bin to identify multi-tooth OFDM/4G LTE combs."""
    n_f = len(best_snr)
    lo = max(0, center_bin - window)
    hi = min(n_f, center_bin + window + 1)
    above = np.where(best_snr[lo:hi] >= thresh)[0] + lo
    peaks: list[int] = []
    for b in above:
        bi = int(b)
        if abs(bi - center_bin) < min_sep:
            continue
        if all(abs(bi - p) >= min_sep for p in peaks):
            peaks.append(bi)
    return len(peaks)


def _extract_and_vet_hits(
    best_snr: np.ndarray,
    best_drift: np.ndarray,
    zero_snr: np.ndarray,
    meta: dict,
    off_packs: list[tuple] | None = None,
    max_hits: int = 20,
) -> list[dict]:
    """
    DISCOVER, never silently skip (V2.1):
    - Checks every candidate peak against ALL flanking OFF (_R_) pointings (R_before + R_after)
    - Tags multi-tooth telecom combs (e.g. 2.6 GHz 4G LTE 45-kHz OFDM combs) and wide stationary 0-Hz stripes
      as 'OFDM_COMB_OR_WIDE_0HZ' instead of mistaking them for narrowband drifting technosignatures.
    """
    cand_idx = np.where(best_snr >= SNR_THRESH)[0]
    order = cand_idx[np.argsort(-best_snr[cand_idx])]
    hits = []
    seen_bins = []
    off_packs = off_packs or []

    for bi in order:
        bi_int = int(bi)
        if any(abs(bi_int - s) <= 12 for s in seen_bins):
            continue
        seen_bins.append(bi_int)
        freq_mhz = meta["fch1"] + bi_int * meta["foff"]
        on_s = float(best_snr[bi_int])
        on_z = float(zero_snr[bi_int])
        dr = float(best_drift[bi_int])
        comb_n = _count_comb_neighbors(best_snr, bi_int, min_sep=10, window=65, thresh=max(8.0, 0.45 * on_s))

        off_s = None
        off_z = None
        for op in off_packs:
            o_bs, _, o_zs, o_meta, _ = op
            if o_meta["foff"] == 0:
                continue
            b_off = int(round((freq_mhz - o_meta["fch1"]) / o_meta["foff"]))
            lo = max(0, b_off - 6)
            hi = min(o_meta["n_f"], b_off + 7)
            if lo < hi:
                cur_os = round(float(np.max(o_bs[lo:hi])), 1)
                cur_oz = round(float(np.max(o_zs[lo:hi])), 1)
                if off_s is None or max(cur_os, cur_oz) > max(off_s, off_z if off_z is not None else -999.0):
                    off_s, off_z = cur_os, cur_oz

        if off_s is None:
            vet_tag = "SINGLE_BEAM_NO_OFF"
        else:
            off_pk = max(off_s, off_z if off_z is not None else -999.0)
            if off_pk >= max(OFF_RFI_THRESH, 0.45 * on_s):
                vet_tag = "RFI_IN_OFF"
            elif off_pk >= OFF_RFI_THRESH:
                vet_tag = "ATTENUATED_IN_OFF"
            elif comb_n >= 2 or on_z >= 0.90 * on_s:
                vet_tag = "OFDM_COMB_OR_WIDE_0HZ"
            else:
                vet_tag = "ON_ONLY_CANDIDATE"

        hits.append({
            "bin": bi_int,
            "freq_mhz": round(float(freq_mhz), 6),
            "drift_hz_s": round(dr, 3),
            "snr": round(on_s, 1),
            "zero_snr": round(on_z, 1),
            "off_snr": off_s,
            "off_zero_snr": off_z,
            "comb_neighbors": comb_n,
            "vet_tag": vet_tag,
        })
        if len(hits) >= max(5000, max_hits):
            break

    priority = {
        "ON_ONLY_CANDIDATE": 0,
        "ATTENUATED_IN_OFF": 1,
        "OFDM_COMB_OR_WIDE_0HZ": 2,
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
    off_packs: list[tuple] | None = None,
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

    off_packs = [op for op in (off_packs or []) if op[3]["foff"] != 0]
    if off_packs:
        # Order panels chronologically if flanking (OFF_1 | ON | OFF_2) or (ON | OFF_1)
        panels = [("ON", meta_on, wn_on, f"ON ({meta_on['source']}) | SNR={hit['snr']:.1f}σ")]
        off_panels = []
        for idx, op in enumerate(off_packs[:2], 1):
            o_bs, _, o_zs, o_meta, o_wn = op
            b_off = int(round((hit["freq_mhz"] - o_meta["fch1"]) / o_meta["foff"]))
            lo, hi = max(0, b_off - 6), min(o_meta["n_f"], b_off + 7)
            pk = max(float(np.max(o_bs[lo:hi])), float(np.max(o_zs[lo:hi]))) if lo < hi else 0.0
            off_panels.append(("OFF", o_meta, o_wn, f"OFF#{idx} ({o_meta['source']}) | max={pk:.1f}σ"))
        if len(off_panels) == 2:
            ordered = [off_panels[0], panels[0], off_panels[1]]
        else:
            ordered = [panels[0], off_panels[0]]

        fig, axes = plt.subplots(1, len(ordered), figsize=(4.6 * len(ordered), 3.8), facecolor="white", sharey=True)
        for ax, (kind, m_p, w_p, title_p) in zip(axes, ordered):
            bc = int(round((hit["freq_mhz"] - m_p["fch1"]) / m_p["foff"]))
            px1, px2 = max(0, bc - hw), min(m_p["n_f"], bc + hw)
            sub_p = w_p[:, px1:px2]
            pf0 = m_p["fch1"] + px1 * m_p["foff"]
            pf1 = m_p["fch1"] + px2 * m_p["foff"]
            ax.imshow(sub_p, aspect="auto", origin="lower", cmap="gray_r", extent=[pf0, pf1, 0, dur_s], vmin=vmin, vmax=vmax)
            col = "#991b1b" if kind == "ON" else "#1e40af"
            ax.set_title(title_p, fontsize=9.0, fontweight="bold", color=col)
            ax.set_xlabel("Frequency (MHz)")
        axes[0].set_ylabel("Time (s)")
        fig.suptitle(
            f"[{hit['vet_tag']}] {hit['freq_mhz']:.6f} MHz | drift={hit['drift_hz_s']:+.2f} Hz/s | comb_n={hit.get('comb_neighbors', 0)}",
            fontsize=10.2, fontweight="bold",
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


def _append_hits_ledger(on_url: str, off_urls_used: list[str], meta: dict, hits: list[dict]) -> None:
    ts_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    on_bn = os.path.basename(on_url)
    off_bns = [os.path.basename(u) for u in off_urls_used]
    with open(HITS_LEDGER_PATH, "a", encoding="utf-8") as f:
        for h in hits:
            rec = {
                "ts_utc": ts_utc,
                "source": meta["source"],
                "on_file": on_bn,
                "off_file": off_bns[0] if off_bns else None,
                "off_files": off_bns,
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
    print(f"[SETI 24/7 V2.1] on_discovered={len(on_urls)} | off_pool={len(off_urls)} | scanned={len(scanned)} | pending_on={len(pending)}")
    if not pending:
        print("[SETI 24/7 V2.1] No new ON/target .h5 files to scan right now.")
        return

    target = pending[0]
    off_partners = _find_flanking_off_partners(target, off_urls)
    tmp_on = "/tmp/seti_current_on.h5"
    tmp_offs = [f"/tmp/seti_current_off_{i}.h5" for i in range(len(off_partners))]
    t0 = time.time()
    try:
        # Parallel download of ON + up to 2 flanking OFFs so total wall time stays ~45s
        dl_tasks = [(target, tmp_on)] + list(zip(off_partners, tmp_offs))

        def _dl_worker(pair):
            u, p = pair
            return u, p, _download_h5(u, p)

        with ThreadPoolExecutor(max_workers=3) as ex:
            dl_results = list(ex.map(_dl_worker, dl_tasks))

        mb_on = dl_results[0][2]
        best_snr, best_drift, zero_snr, meta_on, wn_on = _load_and_dedoppler(tmp_on)

        off_packs = []
        off_urls_ok = []
        mb_off_tot = 0.0
        for u_off, p_off, mb_o in dl_results[1:]:
            try:
                off_packs.append(_load_and_dedoppler(p_off))
                off_urls_ok.append(u_off)
                mb_off_tot += mb_o
            except Exception as e_off:
                print(f"[SETI OFF WARN] Could not load OFF partner {u_off}: {e_off}")

        hits = _extract_and_vet_hits(best_snr, best_drift, zero_snr, meta_on, off_packs=off_packs, max_hits=20)
        n_on_only = sum(1 for h in hits if h["vet_tag"] == "ON_ONLY_CANDIDATE")
        n_comb = sum(1 for h in hits if h["vet_tag"] == "OFDM_COMB_OR_WIDE_0HZ")
        n_atten = sum(1 for h in hits if h["vet_tag"] == "ATTENUATED_IN_OFF")
        n_rfi = sum(1 for h in hits if h["vet_tag"] == "RFI_IN_OFF")

        el = time.time() - t0
        print(
            f"[SETI 24/7 V2.1] {meta_on['source']} ({mb_on:.1f}+{mb_off_tot:.1f} MB, {el:.1f}s) | "
            f"hits={len(hits)} (ON_ONLY={n_on_only}, COMB_0HZ={n_comb}, ATTEN={n_atten}, RFI={n_rfi})"
        )

        st["scanned"].append(target)
        for u_off in off_urls_ok:
            if u_off not in st["scanned"]:
                st["scanned"].append(u_off)
        st["last_file"] = os.path.basename(target)
        st["total_hits"] = int(st.get("total_hits", 0)) + len(hits)
        st["total_on_only"] = int(st.get("total_on_only", 0)) + n_on_only
        _save_state(st)

        if hits:
            _append_hits_ledger(target, off_urls_ok, meta_on, hits)
            top = hits[0]
            out_png = "/tmp/seti_top_hit.png"
            _render_waterfall(wn_on, meta_on, top, out_png, off_packs=off_packs)
            hdr_icon = "🚨 [SETI ON-ONLY CANDIDATE!]" if n_on_only > 0 else "📡 ผลสแกน SETI 24/7 V2.1 (Flanking ON-OFF)"
            off_txt = ", ".join(os.path.basename(u) for u in off_urls_ok) if off_urls_ok else "ไม่มีไฟล์ OFF คู่เทียบ"
            lines = [
                f"{hdr_icon} {meta_on['source']}",
                f"• ON: {os.path.basename(target)} ({mb_on:.1f} MB)",
                f"• OFF ขนาบ: {off_txt}",
                f"• สรุป {len(hits)} จุด (เก็บครบลง seti_hits.jsonl): ON_ONLY={n_on_only} | COMB_0HZ={n_comb} | ATTEN={n_atten} | RFI={n_rfi}",
            ]
            for k, h in enumerate(hits[:4], 1):
                off_s_txt = f", OFF={h['off_snr']:.1f}σ" if h.get("off_snr") is not None else ""
                lines.append(
                    f"{k}) [{h['vet_tag']}] {h['freq_mhz']:.6f} MHz | ON={h['snr']:.1f}σ (0Hz={h['zero_snr']:.1f}σ{off_s_txt}) | drift={h['drift_hz_s']:+.2f} Hz/s"
                )
            _send_tg_photo(out_png, "\n".join(lines))
    except Exception as e:
        print(f"[SETI 24/7 SKIP] {target}: {e}")
        st.setdefault("skipped", []).append(target)
        _save_state(st)
    finally:
        for p in [tmp_on, *tmp_offs]:
            if os.path.isfile(p):
                os.remove(p)


if __name__ == "__main__":
    main()
