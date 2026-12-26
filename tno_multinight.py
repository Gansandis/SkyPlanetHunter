from tno_deep_stack_gpu import check_all_nights_continuity
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
import sep
from scipy.ndimage import binary_dilation
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u
from reproject import reproject_interp
from PIL import Image as PILImage, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fetch_multinight_decam(
    ra_deg: float,
    dec_deg: float,
    bands=("r", "VR", "i", "g"),
    half_size: int = 768,
    min_nights: int = 3,
    max_nights: int = 5,
    min_gap_days: float = 0.7,
    max_span_days: float = 8.0,
):
    """ดึงภาพ DECam 4m ข้าม 3-5 คืนที่ห่างกัน 1-14 วัน เพื่อล่าดาวเคราะห์แคระระยะไกล (TNO)"""
    sia_url = "https://astroarchive.noirlab.edu/api/sia/vohdu"
    params = {
        "POS": f"{ra_deg:.5f},{dec_deg:.5f}",
        "SIZE": "0.05",
        "instrument": "decam",
        "proc_type": "instcal",
        "prod_type": "image",
        "format": "json",
    }
    resp = requests.get(sia_url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    rows = data if isinstance(data, list) else data.get("results", data.get("data", []))
    if not rows:
        return None, None, None, None

    df = pd.DataFrame(rows).dropna(subset=["url", "file_dateobs"]).copy()
    if "ra_center" in df.columns and "dec_center" in df.columns:
        sep_deg = np.hypot(
            (df["ra_center"].astype(float) - ra_deg) * np.cos(np.radians(dec_deg)),
            df["dec_center"].astype(float) - dec_deg,
        )
        df = df[sep_deg <= 0.15].copy()

    df["band"] = df["archive_filename"].apply(
        lambda s: m.group(1) if (m := re.search(r"_ooi_([A-Za-z0-9]+)_", str(s))) else "UNK"
    )
    df = df[df["band"].isin(bands)].copy()
    df["dt_utc"] = pd.to_datetime(df["file_dateobs"], errors="coerce")
    df = df.dropna(subset=["dt_utc"]).sort_values("dt_utc").reset_index(drop=True)
    if len(df) < min_nights:
        return None, None, None, None

    df["mjd"] = Time(df["dt_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist(), format="isot").mjd
    df["night_id"] = (df["mjd"].diff().fillna(0) > 0.35).cumsum()

    # เลือกชุด 3-5 คืนที่ห่างกันในหน้าต่างไม่เกิน max_span_days (เน้น r/VR/i ก่อน g)
    band_rank = {"VR": 4, "r": 4, "i": 3, "g": 1}
    best_cluster, best_score, best_band = None, -1, None
    for b in sorted(df["band"].unique(), key=lambda x: -band_rank.get(x, 0)):
        sub = df[df["band"] == b]
        n_df = sub.groupby("night_id")["mjd"].median().reset_index().sort_values("mjd")
        mjds_n = n_df["mjd"].values
        nids = n_df["night_id"].values
        for i in range(len(mjds_n)):
            picked = [nids[i]]
            last_mjd = mjds_n[i]
            for j in range(i + 1, len(mjds_n)):
                if mjds_n[j] - mjds_n[i] > max_span_days:
                    break
                if mjds_n[j] - last_mjd >= min_gap_days:
                    picked.append(nids[j])
                    last_mjd = mjds_n[j]
                if len(picked) >= max_nights:
                    break
            if len(picked) >= min_nights:
                # V15: ชุดที่ "แน่นที่สุด" ชนะ — TNO 40 AU เคลื่อน ~290 px/วัน หลุด cutout 1536 px ถ้าห่างหลายวัน
                span_d = float(mjds_n[np.where(nids == picked[-1])[0][0]] - mjds_n[i])
                sc = min(len(picked), 4) * 10 + band_rank.get(b, 0) * 2 - span_d * 5.0
                if sc > best_score:
                    best_score = sc
                    best_cluster = picked
                    best_band = b

    if not best_cluster:
        return None, None, None, None

    # ดาวน์โหลดคืนละสูงสุด 2 เฟรมมาทำ Median ประจำคืน (ฆ่ารังสีคอสมิก)
    tasks = []
    for nid in best_cluster:
        ndf = df[(df["band"] == best_band) & (df["night_id"] == nid)].head(3)
        for _, row in ndf.iterrows():
            tasks.append((nid, row["url"], float(row["mjd"])))

    def _dl(args):
        nid, url_i, mjd_i = args
        try:
            r = requests.get(url_i, timeout=120)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hdul:
                hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
                return nid, hdu.data.astype(np.float32), WCS(hdu.header), mjd_i
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=4) as ex:
        loaded = [x for x in ex.map(_dl, tasks) if x is not None]
    if len(loaded) < min_nights:
        return None, None, None, None

    ref_img, ref_wcs = loaded[0][1], loaded[0][2]
    pos = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    px_c, py_c = ref_wcs.world_to_pixel(pos)
    cx = int(np.clip(round(float(px_c)), half_size, ref_img.shape[1] - half_size))
    cy = int(np.clip(round(float(py_c)), half_size, ref_img.shape[0] - half_size))
    sub_wcs = ref_wcs[cy - half_size:cy + half_size, cx - half_size:cx + half_size]

    def _align(item):
        idx_k, (nid, img_i, wcs_i, mjd_i) = item
        if idx_k == 0:
            crop = img_i[cy - half_size:cy + half_size, cx - half_size:cx + half_size]
        else:
            crop, _ = reproject_interp((img_i, wcs_i), sub_wcs, shape_out=(2 * half_size, 2 * half_size))
        if np.isnan(crop).mean() > 0.45:
            return None
        crop = np.nan_to_num(crop, nan=float(np.nanmedian(crop)))
        bkg = sep.Background(np.ascontiguousarray(crop, dtype=np.float64))
        return nid, crop - bkg.back(), mjd_i

    with ThreadPoolExecutor(max_workers=4) as ex_al:
        aligned_raw = [x for x in ex_al.map(_align, enumerate(loaded)) if x is not None]

    # รวมเฟรมในคืนเดียวกันเป็นภาพ Median ประจำคืน
    night_imgs, night_mjds = [], []
    for nid in best_cluster:
        group = [x for x in aligned_raw if x[0] == nid]
        if not group:
            continue
        arrs = [x[1] for x in group]
        comb = np.minimum(arrs[0], arrs[1]) if len(arrs) == 2 else np.median(arrs, axis=0)
        night_imgs.append(comb.astype(np.float32))
        night_mjds.append(float(np.mean([x[2] for x in group])))

    if len(night_imgs) < min_nights:
        return None, None, None, None
    return np.array(night_imgs, dtype=np.float32), np.array(night_mjds, dtype=np.float64), sub_wcs, best_band


def link_multinight_tno(
    night_imgs: np.ndarray,
    night_mjds: np.ndarray,
    px_scale: float = 0.263,
    min_arcsec_hr: float = 0.2,
    max_arcsec_hr: float = 5.5,
    snr_thresh: float = 6.0,
    tol_px: float = 12.0,
):
    """เชื่อมจุดแสงที่วิ่งเป็นเส้นตรงข้าม 3+ คืน (Tracklet Linking) สำหรับวัตถุไกล 30-250+ AU"""
    N, H, W = night_imgs.shape
    static_med = np.nanmedian(night_imgs, axis=0)
    second_min = np.sort(np.nan_to_num(night_imgs, nan=0.0), axis=0)[1]
    bg_med = float(np.nanmedian(second_min))
    bg_mad = float(np.nanmedian(np.abs(second_min - bg_med))) * 1.4826 + 1e-6
    static_mask = binary_dilation((second_min - bg_med) > (5.0 * bg_mad), iterations=2)

    diff_imgs = np.nan_to_num(night_imgs - static_med[None, :, :], nan=0.0)
    diff_imgs[:, static_mask] = 0.0
    check_imgs = (night_imgs - static_med[None, :, :]).astype(np.float32)
    check_imgs[:, static_mask] = np.nan

    # สกัดจุดแสงในแต่ละคืนด้วย SEP
    cat_per_night = []
    for i in range(N):
        d = np.ascontiguousarray(diff_imgs[i], dtype=np.float64)
        rms = float(np.nanmedian(np.abs(d - np.nanmedian(d)))) * 1.4826 + 1e-6
        d = d - float(np.nanmedian(d))
        if float(np.mean(d > snr_thresh * rms)) > 0.02:
            cat_per_night.append([])
            continue
        sep.set_sub_object_limit(8192)
        try:
            objs = sep.extract(d, thresh=snr_thresh, err=rms, minarea=4, deblend_nthresh=16, deblend_cont=0.05)
        except Exception:
            cat_per_night.append([])
            continue
        pts = []
        for o in objs:
            x, y = float(o["x"]), float(o["y"])
            if x < 20 or x > W - 20 or y < 20 or y > H - 20:
                continue
            elong = float(o["a"]) / max(float(o["b"]), 1e-3)
            if elong > 1.65 or o['npix'] > 90:
                continue
            # Ring Check: ดาวจริงต้องไม่มีหางรังสีคอสมิกสว่างล้นออกมาในวง 5-12 px
            ix, iy = int(round(x)), int(round(y))
            sub = d[max(0, iy-12):min(H, iy+13), max(0, ix-12):min(W, ix+13)]
            sy_g, sx_g = np.ogrid[:sub.shape[0], :sub.shape[1]]
            cy_s, cx_s = iy - max(0, iy-12), ix - max(0, ix-12)
            rr2 = (sy_g - cy_s)**2 + (sx_g - cx_s)**2
            ring = sub[(rr2 >= 25) & (rr2 <= 144)]
            if ring.size > 0 and int(np.sum(ring > 4.0 * rms)) >= 4:
                continue
            pts.append({"night": i, "mjd": float(night_mjds[i]), "x": x, "y": y, "flux": float(o["flux"]), "snr": float(o["peak"] / rms)})
        cat_per_night.append(pts)

    # เชื่อมคู่คืนที่ 0 -> คืนที่ 1 (หรือคืนถัดไป) แล้วทำนายตำแหน่งในคืนที่ 3+
    tracks = []
    used_sig = set()
    for i in range(N - 2):
        for j in range(i + 1, N - 1):
            dt_hr = (night_mjds[j] - night_mjds[i]) * 24.0
            if dt_hr <= 0.1:
                continue
            for p1 in cat_per_night[i]:
                for p2 in cat_per_night[j]:
                    if not (0.35 <= p2["flux"] / max(p1["flux"], 1e-6) <= 2.8):
                        continue
                    vx = (p2["x"] - p1["x"]) / dt_hr
                    vy = (p2["y"] - p1["y"]) / dt_hr
                    v_arcsec = float(np.hypot(vx, vy) * px_scale)
                    if not (min_arcsec_hr <= v_arcsec <= max_arcsec_hr):
                        continue

                    matched = [p1, p2]
                    for k in range(j + 1, N):
                        dt_k = (night_mjds[k] - night_mjds[i]) * 24.0
                        px_pred = p1["x"] + vx * dt_k
                        py_pred = p1["y"] + vy * dt_k
                        best_p, best_d = None, tol_px
                        for pk in cat_per_night[k]:
                            if not (0.35 <= pk["flux"] / max(p1["flux"], 1e-6) <= 2.8):
                                continue
                            dist = float(np.hypot(pk["x"] - px_pred, pk["y"] - py_pred))
                            if dist < best_d:
                                best_d = dist
                                best_p = pk
                        if best_p is not None:
                            matched.append(best_p)

                    if len(matched) >= 3:
                        dt0_hr = (p1["mjd"] - float(night_mjds[0])) * 24.0
                        x0_t0 = p1["x"] - vx * dt0_hr
                        y0_t0 = p1["y"] - vy * dt0_hr
                        allow_empty = 1 if (N >= 5 and len(matched) >= 4) else 0
                        cont_ok, _, _, _, emp_n, cont_note = check_all_nights_continuity(
                            check_imgs, night_mjds, x0_t0, y0_t0, vx, vy,
                            aperture_r=1, detect_sigma=1.5, max_empty_in_bounds=allow_empty, edge_margin=20
                        )
                        if not cont_ok:
                            continue
                        sig = (round(p1["x"] / 8), round(p1["y"] / 8), round(vx, 1), round(vy, 1))
                        if sig in used_sig:
                            continue
                        used_sig.add(sig)
                        est_au = 148.0 / max(v_arcsec, 0.1)
                        tracks.append({
                            "points": matched,
                            "vx_px_hr": vx,
                            "vy_px_hr": vy,
                            "v_arcsec_hr": v_arcsec,
                            "est_au": est_au,
                            "mean_snr": float(np.mean([p["snr"] for p in matched])),
                                "cont_note": cont_note if "cont_note" in locals() else "",
                                "est_au_note": "approx (near opposition)",
                        })

    tracks.sort(key=lambda t: (-len(t["points"]), -t["mean_snr"]))
    dedup, used_pts = [], []
    for tr in tracks:
        cur = {(p["night"], round(p["x"] / 6), round(p["y"] / 6)) for p in tr["points"]}
        if any(len(cur & prev) >= 2 for prev in used_pts):
            continue
        dedup.append(tr)
        used_pts.append(cur)
    return dedup, diff_imgs


def render_tno_motion_proof(diff_imgs, night_mjds, track, png_path, gif_path, crop_r=30, skybot_text=""):
    """สร้างภาพ ApJ แสดงครบทุกคืน (วงแดง=เชื่อมติด, วงน้ำเงินประ=คืนที่ไม่ได้เชื่อม) + Motion Track + Blink GIF"""
    pts = track["points"]
    linked_map = {p["night"]: p for p in pts}
    n_total, H, W = diff_imgs.shape
    t0_mjd = float(night_mjds[0])
    p_ref = pts[0]
    vx, vy = float(track["vx_px_hr"]), float(track["vy_px_hr"])

    def _pred_xy(ni):
        dt_hr = (float(night_mjds[ni]) - float(p_ref["mjd"])) * 24.0
        return float(p_ref["x"]) + vx * dt_hr, float(p_ref["y"]) + vy * dt_hr

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.0,
    })

    ncols = n_total + 1
    fig, axes = plt.subplots(1, ncols, figsize=(3.1 * ncols, 3.4), facecolor="#ffffff")
    if ncols == 1:
        axes = [axes]

    for ni in range(n_total):
        ax = axes[ni]
        is_linked = ni in linked_map
        if is_linked:
            px, py = float(linked_map[ni]["x"]), float(linked_map[ni]["y"])
            tag = f"LINKED | SNR={linked_map[ni]['snr']:.1f}"
            ec, ls = "#dc2626", "-"
        else:
            px, py = _pred_xy(ni)
            tag = "UNLINKED (check)"
            ec, ls = "#2563eb", "--"

        cx, cy = int(round(px)), int(round(py))
        dt_d = float(night_mjds[ni]) - t0_mjd
        if 0 <= cx < W and 0 <= cy < H:
            y0, y1 = max(0, cy - crop_r), min(H, cy + crop_r)
            x0, x1 = max(0, cx - crop_r), min(W, cx + crop_r)
            patch = diff_imgs[ni, y0:y1, x0:x1]
            fin = patch[np.isfinite(patch)]
            if fin.size > 0:
                v_lo, v_hi = np.percentile(fin, 5), np.percentile(fin, 99.5)
                ax.imshow(patch, origin="lower", cmap="gray_r", vmin=v_lo, vmax=max(v_hi, v_lo + 1e-3))
                ax.scatter([cx - x0], [cy - y0], s=260, facecolors="none", edgecolors=ec, linewidths=1.6, linestyles=ls)
        else:
            tag = "OUT OF BOUNDS"
            ax.text(0.5, 0.5, "OOB", ha="center", va="center", transform=ax.transAxes, fontsize=10, color="#6b7280")

        ax.set_title(f"Night {ni+1} (+{dt_d:.1f} d)\n{tag}", fontsize=9.0, color="#111111")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_t = axes[-1]
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    pad = 45
    tx0, tx1 = max(0, int(min(xs)) - pad), min(W, int(max(xs)) + pad)
    ty0, ty1 = max(0, int(min(ys)) - pad), min(H, int(max(ys)) + pad)
    max_proj = np.nanmax(diff_imgs[[p["night"] for p in pts], ty0:ty1, tx0:tx1], axis=0)
    v_lo, v_hi = np.nanpercentile(max_proj, 10), np.nanpercentile(max_proj, 99.6)
    ax_t.imshow(max_proj, origin="lower", cmap="gray_r", vmin=v_lo, vmax=max(v_hi, v_lo + 1e-3))
    for k in range(len(pts)):
        ax_t.scatter([pts[k]["x"] - tx0], [pts[k]["y"] - ty0], s=140, facecolors="none", edgecolors="#dc2626", linewidths=1.4)
        ax_t.text(pts[k]["x"] - tx0 + 6, pts[k]["y"] - ty0 + 6, f"N{pts[k]['night']+1}", color="#dc2626", fontsize=8.5, fontweight="bold")
        if k < len(pts) - 1:
            ax_t.annotate(
                "",
                xy=(pts[k + 1]["x"] - tx0, pts[k + 1]["y"] - ty0),
                xytext=(pts[k]["x"] - tx0, pts[k]["y"] - ty0),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
            )
    ax_t.set_title(f"Motion Track ({track['v_arcsec_hr']:.2f}\"/hr)\nEst. Dist ~{track['est_au']:.0f} AU", fontsize=9.0, color="#111111")
    ax_t.set_xticks([])
    ax_t.set_yticks([])

    note_txt = f" | {track.get('cont_note', '')}" if track.get("cont_note") else ""
    sb_suffix = (f" | {skybot_text}" if skybot_text else "") + note_txt
    fig.suptitle(
        f"Multi-Night TNO Check | {len(pts)}/{n_total} Linked Nights | v = {track['v_arcsec_hr']:.2f} arcsec/hr (~{track['est_au']:.0f} AU approx){sb_suffix}",
        fontsize=10.5, color="#111111", y=1.02
    )
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, facecolor="#ffffff", bbox_inches="tight")
    plt.close(fig)

    gif_frames = []
    for ni in range(n_total):
        sub = diff_imgs[ni, ty0:ty1, tx0:tx1]
        lo, hi = np.nanpercentile(sub, 5), np.nanpercentile(sub, 99.5)
        norm = np.clip((np.nan_to_num(sub, nan=lo) - lo) / max(hi - lo, 1e-3), 0, 1)
        rgb = np.stack([255 - (norm * 255).astype(np.uint8)] * 3, axis=-1)
        im = PILImage.fromarray(np.flipud(rgb)).resize((280, 280), PILImage.NEAREST)
        draw = ImageDraw.Draw(im)
        if ni in linked_map:
            px, py = float(linked_map[ni]["x"]), float(linked_map[ni]["y"])
            col, lbl = (220, 38, 38), "LINKED"
        else:
            px, py = _pred_xy(ni)
            col, lbl = (37, 99, 235), "UNLINKED"
        sx = (px - tx0) / max(tx1 - tx0, 1) * 280
        sy = (1.0 - (py - ty0) / max(ty1 - ty0, 1)) * 280
        draw.ellipse([sx - 12, sy - 12, sx + 12, sy + 12], outline=col, width=2)
        dt_d = float(night_mjds[ni]) - t0_mjd
        draw.rectangle([4, 4, 210, 24], fill=(255, 255, 255))
        draw.text((8, 8), f"Night {ni+1} (+{dt_d:.1f} d) {lbl}", fill=col)
        gif_frames.append(im)
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=600, loop=0)
    return png_path, gif_path
