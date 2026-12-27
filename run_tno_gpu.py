from __future__ import annotations

try:
    import os as _os
    from kaggle_secrets import UserSecretsClient
    _sc = UserSecretsClient()
    for _k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if not _os.environ.get(_k):
            _v = _sc.get_secret(_k)
            if _v:
                _os.environ[_k] = _v
except Exception:
    pass

import importlib
import json
import os
import time
import numpy as np
import torch
from scipy.ndimage import binary_dilation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from decam_sweeper import DEEP_CENTERS
from tno_multinight import fetch_multinight_decam
from tno_deep_stack_gpu import build_velocity_grid, run_multinight_digital_tracking
from tno_velocity_prior import prior_velocity_grid, velocity_to_distance_au
from orbit_linker import fit_and_link_orbit, predict_ephemeris
from mpc_reporter import build_mpc_report
from notifier import send_alert

_REQ = importlib.import_module("requests")
TNO_TOPIC_ID = 5


def _extract_night_astrometry(check_m: np.ndarray, t_arr: np.ndarray, sub_wcs, c, sum_snrs) -> list[list[float]]:
    """Measure subpixel centroid (clamped within 1.8 px of track) on each detected night and convert via WCS."""
    if sub_wcs is None:
        return []
    dt_hr = (t_arr - t_arr[0]) * 24.0
    x0, y0 = float(c.x0), float(c.y0)
    vx, vy = float(c.vx_px_hr), float(c.vy_px_hr)
    h, w = check_m.shape[1], check_m.shape[2]
    obs_nights = []
    for k in range(check_m.shape[0]):
        s_val = sum_snrs[k] if k < len(sum_snrs) else None
        if s_val is None or s_val < 1.2:
            continue
        xk, yk = x0 + vx * dt_hr[k], y0 + vy * dt_hr[k]
        ix, iy = int(round(xk)), int(round(yk))
        xf, yf = xk, yk
        if 2 <= ix < w - 2 and 2 <= iy < h - 2:
            sub = np.nan_to_num(check_m[k, iy - 2:iy + 3, ix - 2:ix + 3], nan=0.0)
            pos = np.maximum(sub, 0.0)
            tot = float(np.sum(pos))
            if tot > 0:
                yy, xx = np.mgrid[iy - 2:iy + 3, ix - 2:ix + 3]
                cx = float(np.sum(xx * pos) / tot)
                cy = float(np.sum(yy * pos) / tot)
                if np.hypot(cx - xk, cy - yk) <= 1.8:
                    xf, yf = cx, cy
        sc = sub_wcs.pixel_to_world(xf, yf)
        obs_nights.append([round(float(t_arr[k]), 6), round(float(sc.ra.deg), 6), round(float(sc.dec.deg), 6)])
    return obs_nights


def build_grid_fields(centers, half=2, step=0.25):
    fields = []
    for name, ra0, dec0 in centers:
        idx = 1
        for iy in range(-half, half + 1):
            for ix in range(-half, half + 1):
                fields.append((f"{name}-W{idx:02d}", round(ra0 + ix * step, 4), round(dec0 + iy * step, 4)))
                idx += 1
    return fields


def _build_v13_mask(arr: np.ndarray, bg_med: np.ndarray, bg_mad: np.ndarray):
    if arr.shape[0] >= 3:
        second_min = np.sort(arr, axis=0)[1]
    else:
        second_min = np.nanmin(arr, axis=0)
    # 1) Static stars + wider halo ring mask
    static_mask = binary_dilation((second_min - bg_med) > (3.5 * bg_mad), iterations=5)
    # 2) Non-finite pixels
    bad_mask = ~np.all(np.isfinite(arr), axis=0)
    mask = static_mask | bad_mask
    # 3) Vertical bleed-column mask (>15% masked in a column)
    col_frac = np.mean(mask, axis=0)
    bleed_cols = col_frac > 0.15
    if np.any(bleed_cols):
        bleed_cols = binary_dilation(bleed_cols, iterations=1)
        mask[:, bleed_cols] = True
    return mask


def _sum_ap_snr_and_dipole(img: np.ndarray, x: float, y: float, r_ap=2.0, r_in=6.0, r_out=10.0):
    h, w = img.shape
    ix, iy = int(round(x)), int(round(y))
    if ix < 2 or ix >= w - 2 or iy < 2 or iy >= h - 2:
        return np.nan, False
    y1, y2 = max(0, iy - int(r_out)), min(h, iy + int(r_out) + 1)
    x1, x2 = max(0, ix - int(r_out)), min(w, ix + int(r_out) + 1)
    yy, xx = np.ogrid[y1:y2, x1:x2]
    d = np.hypot(xx - x, yy - y)
    sub = img[y1:y2, x1:x2]
    ann = sub[(d >= r_in) & (d <= r_out) & np.isfinite(sub)]
    ap = sub[(d <= r_ap) & np.isfinite(sub)]
    near = sub[(d <= 4.0) & np.isfinite(sub)]
    if ann.size < 10 or ap.size == 0 or near.size == 0:
        return np.nan, False
    med = float(np.median(ann))
    rms = 1.4826 * float(np.median(np.abs(ann - med))) + 1e-6
    snr_sum = float(np.sum(ap - med) / (rms * np.sqrt(ap.size)))
    is_dipole = (float(np.max(near) - med) > 4.5 * rms) and (float(np.min(near) - med) < -4.5 * rms)
    return snr_sum, is_dipole


def _vet_candidate(check_m: np.ndarray, raw_arr: np.ndarray, bg_med: np.ndarray, t_arr: np.ndarray, c):
    dt_hr = (t_arr - t_arr[0]) * 24.0
    x0, y0 = float(c.x0), float(c.y0)
    vx, vy = float(c.vx_px_hr), float(c.vy_px_hr)
    sum_snrs = []
    dipoles = 0
    low_fin = 0
    raw_static = 0
    sky_med = float(np.nanmedian(bg_med))
    sky_rms = 1.4826 * float(np.nanmedian(np.abs(bg_med - sky_med))) + 1e-6
    h, w = check_m.shape[1], check_m.shape[2]
    for k in range(check_m.shape[0]):
        xk, yk = x0 + vx * dt_hr[k], y0 + vy * dt_hr[k]
        ix, iy = int(round(xk)), int(round(yk))
        if 0 <= ix < w and 0 <= iy < h:
            bx = check_m[k, max(0, iy - 20):min(h, iy + 21), max(0, ix - 20):min(w, ix + 21)]
            if bx.size == 0 or float(np.mean(np.isfinite(bx))) < 0.85:
                low_fin += 1
            if float(bg_med[iy, ix] - sky_med) > 3.5 * sky_rms:
                raw_static += 1
        s, dip = _sum_ap_snr_and_dipole(check_m[k], xk, yk)
        sum_snrs.append(None if not np.isfinite(s) else round(s, 2))
        if dip:
            dipoles += 1
    valid = [s for s in sum_snrs if s is not None]
    if len(valid) < 4:
        return sum_snrs, "FEW_NIGHTS"
    if low_fin >= 1:
        return sum_snrs, "EDGE_OR_BLEED"
    if raw_static >= 1:
        return sum_snrs, "RAW_STATIC"
    if any(s < -3.0 for s in valid):
        return sum_snrs, "TROUGH"
    if dipoles >= 2:
        return sum_snrs, "DIPOLE"
    n_pos2 = sum(1 for s in valid if s >= 2.0)
    if n_pos2 < max(3, len(valid) - 1):
        return sum_snrs, "WEAK_SUM"
    if max(valid) > 4.0 * max(1.0, float(np.median(valid))):
        return sum_snrs, "SPIKE"
    return sum_snrs, "PASS"


def _skybot_tag(ra_deg: float, dec_deg: float, mjd: float, radius_arcsec: float = 60.0) -> str:
    jd = float(mjd) + 2400000.5
    url = "https://" + "ssp.imcce.fr/webservices/skybot/api/conesearch.php"
    try:
        r = getattr(_REQ, "get")(url, params={
            "-ep": f"{jd:.6f}", "-ra": f"{ra_deg:.6f}", "-dec": f"{dec_deg:.6f}",
            "-rs": radius_arcsec, "-mime": "text", "-output": "object",
        }, timeout=10)
        if r.status_code != 200 or "No solar system object" in r.text:
            return "ไม่พบใน SkyBoT (60\")"
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        if not lines:
            return "ไม่พบใน SkyBoT (60\")"
        return "SkyBoT: " + lines[0][:60]
    except Exception:
        return "SkyBoT: ข้าม (timeout)"


def _render_proof_png(raw_arr: np.ndarray, check_m: np.ndarray, t_arr: np.ndarray, fname: str, band: str,
                      ora: float, odec: float, c, sum_snrs, out_path: str, crop_r: int = 22):
    dt_hr = (t_arr - t_arr[0]) * 24.0
    n = check_m.shape[0]
    x0, y0 = float(c.x0), float(c.y0)
    vx, vy = float(c.vx_px_hr), float(c.vy_px_hr)
    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5.2), facecolor="white")
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for k in range(n):
        xk = x0 + vx * dt_hr[k]
        yk = y0 + vy * dt_hr[k]
        ix, iy = int(round(xk)), int(round(yk))
        x1, x2 = max(0, ix - crop_r), min(check_m.shape[2], ix + crop_r)
        y1, y2 = max(0, iy - crop_r), min(check_m.shape[1], iy + crop_r)
        for ri, (lbl, cube) in enumerate((("RAW", raw_arr), ("DIFF", check_m))):
            ax = axes[ri, k]
            cut = cube[k, y1:y2, x1:x2]
            fin = cut[np.isfinite(cut)]
            vmax = float(np.percentile(fin, 99.0)) if fin.size else 1.0
            vmin = float(np.percentile(fin, 5.0)) if fin.size else -1.0
            ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=max(vmax, vmin + 1e-3))
            ax.plot(xk - x1, yk - y1, marker="o", ms=11, mfc="none", mec="#dc2626", mew=1.2)
            st = "NaN" if sum_snrs[k] is None else f"{sum_snrs[k]:+.1f}"
            ax.set_title(f"{lbl} N{k+1} (+{dt_hr[k]/24.0:.1f}d)\nSNR={st}" if ri == 1 else f"{lbl} N{k+1} (+{dt_hr[k]/24.0:.1f}d)",
                         fontsize=8.0, color="#111111")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        f"{fname} | RA={ora:.5f}, Dec={odec:+.5f} | stack={float(c.stack_snr):.2f} | band={band}",
        fontsize=9.5, fontweight="bold", color="#111111",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _send_tg_photo(png_path: str, caption: str, fallback_title: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id or not os.path.isfile(png_path):
        send_alert(fallback_title, caption, topic="tno")
        return False
    url = "https://" + f"api.telegram.org/bot{token}/sendPhoto"
    try:
        with open(png_path, "rb") as pf:
            r = getattr(_REQ, "post")(
                url,
                data={
                    "chat_id": chat_id,
                    "message_thread_id": TNO_TOPIC_ID,
                    "caption": caption[:1000],
                },
                files={"photo": pf},
                timeout=20,
            )
        if r.status_code == 200:
            return True
    except Exception:
        pass
    send_alert(fallback_title, caption, topic="tno")
    return False


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start_field = int(os.environ.get("SPH_START_FIELD", "1"))
    worker_id = int(os.environ.get("SPH_WORKER_ID", "0"))
    num_workers = int(os.environ.get("SPH_NUM_WORKERS", "1"))
    stack_snr = float(os.environ.get("SPH_TNO_SNR", "5.5"))

    all_fields = build_grid_fields(DEEP_CENTERS)
    rem = all_fields[max(0, start_field - 1):]
    my_fields = [f for i, f in enumerate(rem) if i % num_workers == worker_id]
    max_vels = int(os.environ.get("SPH_MAX_VELS", "6000"))
    skip_path = f"/kaggle/working/tno_skips_w{worker_id}.jsonl" if os.path.isdir("/kaggle/working") else f"/tmp/tno_skips_w{worker_id}.jsonl"

    def _log_skip(fname_, reason_, extra_=None):
        # DISCOVER, never silently skip: ทุกฟิลด์ที่ข้ามต้องมีเหตุผลใน ledger
        rec_ = {"field": fname_, "reason": reason_}
        rec_.update(extra_ or {})
        with open(skip_path, "a", encoding="utf-8") as sf:
            sf.write(json.dumps(rec_) + "\n")

    print(f"[run_tno_gpu V15] device={device} | fields={len(my_fields)}/{len(all_fields)} | worker={worker_id}/{num_workers} | prior-velocity grid (max {max_vels})")

    t_start = time.time()
    n_ok = n_skip = n_dup_crop = n_hits = n_pass = 0
    seen_corners = set()
    log_path = f"/kaggle/working/tno_hits_w{worker_id}.jsonl"

    for i, (fname, ra, dec) in enumerate(my_fields, 1):
        el_min = (time.time() - t_start) / 60.0
        print(f"\n=== [{i}/{len(my_fields)}] {fname} | RA={ra}, Dec={dec} | {el_min:.1f} min ===")
        try:
            res = fetch_multinight_decam(ra, dec)
            if not res or res[0] is None:
                n_skip += 1
                _log_skip(fname, "NO_TIGHT_CADENCE")
                print(" [SKIP] no tight multi-night cadence (<=8d, >=3 nights)")
                continue
            imgs, mjds = res[0], res[1]
            sub_wcs = res[2] if len(res) > 2 else None
            band = res[3] if len(res) > 3 else "?"
            arr = np.asarray(imgs, dtype=np.float32)
            t_arr = np.asarray(mjds, dtype=np.float64)
            if arr.ndim != 3 or arr.shape[0] < 3:
                n_skip += 1
                _log_skip(fname, "TOO_FEW_NIGHTS")
                continue

            # Deduplicate clamped identical CCD crops
            if sub_wcs is not None:
                c00 = sub_wcs.pixel_to_world(0, 0)
                ckey = (round(float(c00.ra.deg), 3), round(float(c00.dec.deg), 3), int(round(float(t_arr[0]), 2)))
                if ckey in seen_corners:
                    n_dup_crop += 1
                    print(f" [SKIP-DUP] identical CCD crop corner={ckey}")
                    continue
                seen_corners.add(ckey)

            # V15: กริดความเร็วจากเรขาคณิตจริง (15-400 AU) ตามฟิลด์/เวลา/ช่วงคืน
            span_days = float(t_arr[-1] - t_arr[0])
            vels, vinfo = prior_velocity_grid(ra, dec, float(t_arr[0]), span_days, wcs=sub_wcs, max_vels=max_vels)
            if not vels:
                n_skip += 1
                _log_skip(fname, vinfo.get("tag", "NO_VELOCITIES"), {"span_days": round(span_days, 2), "n_nights": int(arr.shape[0])})
                print(f" [SKIP] span={span_days:.1f}d {vinfo.get('tag')} (วัตถุ 15-400 AU หลุด cutout)")
                continue
            print(f" [V15] nights={arr.shape[0]} span={span_days:.1f}d vels={len(vels)} d={vinfo['d_range_au'][0]:.0f}-{vinfo['d_range_au'][1]:.0f}AU smear={vinfo['smear_px']:.1f}px")

            # Apply static star + halo + bleed-column mask BEFORE GPU tracking
            bg_med = np.nanmedian(arr, axis=0)
            bg_mad = np.nanmedian(np.abs(arr - bg_med), axis=0) + 1e-6
            mask = _build_v13_mask(arr, bg_med, bg_mad)
            diff_m = np.where(mask, 0.0, arr - bg_med).astype(np.float32)
            check_m = np.where(mask, np.nan, arr - bg_med).astype(np.float32)

            cands = run_multinight_digital_tracking(
                diff_m, t_arr,
                vel_grid=vels,
                stack_snr_thresh=stack_snr,
                drop_top=1,
                per_night_sigma=1.5,
                max_empty_in_bounds=1 if arr.shape[0] >= 5 else 0,
                edge_margin=16,
                device=device,
                refine_dv=vinfo["dv"],
            )
            n_ok += 1
            passed_alert = []
            for c in cands:
                n_hits += 1
                if sub_wcs is not None:
                    sc = sub_wcs.pixel_to_world(float(c.x0), float(c.y0))
                    ora, odec = round(float(sc.ra.deg), 6), round(float(sc.dec.deg), 6)
                else:
                    ora, odec = float(ra), float(dec)
                sum_snrs, vet_tag = _vet_candidate(check_m, arr, bg_med, t_arr, c)
                obs_nights = _extract_night_astrometry(check_m, t_arr, sub_wcs, c, sum_snrs)
                rec = {
                    "field": fname, "ra": ra, "dec": dec,
                    "obj_ra": ora, "obj_dec": odec, "band": band,
                    "mjd0": round(float(t_arr[0]), 5),
                    "x0": round(float(c.x0), 2), "y0": round(float(c.y0), 2),
                    "vx": round(float(c.vx_px_hr), 4), "vy": round(float(c.vy_px_hr), 4),
                    "stack_snr": round(float(c.stack_snr), 2),
                    "det_nights": int(c.detected_nights),
                    "in_bounds": int(c.in_bounds_nights),
                    "pass": bool(c.passed_continuity),
                    "sum_snrs": sum_snrs,
                    "vet_tag": vet_tag,
                    "obs_nights": obs_nights,
                    "span_days": round(span_days, 2),
                    "n_vels": len(vels),
                    "d_est_au": velocity_to_distance_au(c.vx_px_hr, c.vy_px_hr, ora, odec, float(t_arr[0]), wcs=sub_wcs),
                }
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")
                print(f" [HIT] {fname} ({ora:.4f},{odec:+.4f}) SNR={c.stack_snr:.2f} vet={vet_tag} sum={sum_snrs}")
                if c.passed_continuity and vet_tag == "PASS" and 5.5 <= float(c.stack_snr) <= 150.0:
                    passed_alert.append((c, ora, odec, sum_snrs, obs_nights))

            if passed_alert:
                passed_alert.sort(key=lambda x: float(x[0].stack_snr), reverse=True)
                mpc_out_path = f"/kaggle/working/tno_mpc80_w{worker_id}.txt" if os.path.isdir("/kaggle/working") else f"/tmp/tno_mpc80_w{worker_id}.txt"
                for k_idx, (c, ora, odec, sum_snrs, obs_nights) in enumerate(passed_alert[:1], 1):
                    n_pass += 1
                    sb = _skybot_tag(ora, odec, float(t_arr[0]))
                    orbit_line = ""
                    if len(obs_nights) >= 3:
                        try:
                            fit = fit_and_link_orbit(obs_nights)
                            el = fit["elements"]
                            ep1 = predict_ephemeris(fit, [obs_nights[-1][0] + 1.0])[0]
                            orbit_line = (
                                f"\n• วงโคจร 2-Body: {el['orbit_class']} | r={fit['r_helio_au']:.1f} AU "
                                f"(a={el['a_au']:.1f} AU, e={el['e']:.2f}, i={el['inc_deg']:.1f}°, RMS={fit['rms_arcsec']:.2f}\")"
                                f"\n• ทำนาย +1 วัน ({ep1['iso_utc'][:10]}): RA={ep1['ra_deg']:.5f}, Dec={ep1['dec_deg']:+.5f}"
                            )
                            mpc_block = build_mpc_report(
                                [{
                                    "desig": f"T{i:03d}W{worker_id}",
                                    "mjds": [o[0] for o in obs_nights],
                                    "ras": [o[1] for o in obs_nights],
                                    "decs": [o[2] for o in obs_nights],
                                    "band": band if band != "?" else "r",
                                }],
                                obs_code="W84",
                            )
                            with open(mpc_out_path, "a", encoding="utf-8") as mf:
                                mf.write(f"# {fname} | stack_snr={float(c.stack_snr):.2f} | r={fit['r_helio_au']:.2f} AU ({el['orbit_class']})\n")
                                mf.write(mpc_block + "\n")
                        except Exception as e_orb:
                            print(f" [ORBIT WARN] {fname}: {e_orb}")
                    out_work = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp"
                    png_path = f"{out_work}/tno_v15_{fname}_r{k_idx}.png"
                    _render_proof_png(arr, check_m, t_arr, fname, band, ora, odec, c, sum_snrs, png_path)
                    vmag = float(np.hypot(c.vx_px_hr, c.vy_px_hr))
                    caption = (
                        f"🧊 พบผู้ต้องสงสัย TNO (V15 ผ่านกรองภาพ + จับวงโคจร)\n"
                        f"• ฟิลด์: {fname} ({band}) #{k_idx}/{len(passed_alert)}\n"
                        f"• พิกัดจริง: RA={ora:.5f}, Dec={odec:+.5f}\n"
                        f"• ความชัด: stack={float(c.stack_snr):.2f}σ | sum={sum_snrs}\n"
                        f"• ความเร็ว: {vmag:.3f} px/ชม. ({c.detected_nights}/{c.in_bounds_nights} คืน)\n"
                        f"• {sb}{orbit_line}"
                    )
                    _send_tg_photo(png_path, caption, f"🧊 [TNO V15] {fname}")
                    time.sleep(1.5)
        except Exception as e:
            n_skip += 1
            print(f" [SKIP] {fname}: {e}")

        if i % 15 == 0 or i == len(my_fields):
            send_alert(
                f"📊 [TNO V15 Progress] {i}/{len(my_fields)}",
                f"loaded={n_ok} | dup_skip={n_dup_crop} | skip={n_skip} | hits={n_hits} | pass_photo={n_pass} | {(time.time()-t_start)/60:.1f} min",
                topic="tno",
            )

    print(f"\n✅ TNO V15 Done: loaded={n_ok} | dup_skip={n_dup_crop} | skip={n_skip} | hits={n_hits} | pass_photo={n_pass} | {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
