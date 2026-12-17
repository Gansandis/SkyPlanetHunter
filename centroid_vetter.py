import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import astropy.units as u
from astropy.coordinates import SkyCoord
import lightkurve as lk

warnings.filterwarnings("ignore")

TESS_PIXSCALE_ARCSEC = 21.0


def _subpixel_centroid(img, cy, cx, r=1):
    h, w = img.shape
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    cut = np.maximum(np.nan_to_num(img[y0:y1, x0:x1], nan=0.0), 0.0)
    tot = float(np.sum(cut))
    if tot <= 0:
        return float(cx), float(cy)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float(np.sum(xx * cut) / tot), float(np.sum(yy * cut) / tot)


def vet_centroid_from_tic(tic_id: str, period_d: float = None, t0_btjd: float = None, dur_d: float = None, plot_path: str = None):
    """
    ผ่าพิกเซล TESS (TargetPixelFile) ตรวจ Difference Image + Centroid Shift
    เพื่อแยกแยะว่าแสงตกบนตัวดาวเป้าหมายจริง (ON-TARGET) หรือรั่วจากดาวข้างเคียง (OFF-TARGET / BLEND)
    """
    sr = lk.search_targetpixelfile(tic_id, mission="TESS", author="SPOC", exptime=120)
    if len(sr) == 0:
        sr = lk.search_targetpixelfile(tic_id, mission="TESS", author="SPOC")
    if len(sr) == 0:
        return {"status": "no_tpf"}

    tpf = sr[0].download()
    if tpf is None:
        return {"status": "download_failed"}

    lc = tpf.to_lightcurve(aperture_mask="pipeline").remove_nans().normalize()
    if period_d is None or t0_btjd is None:
        flat = lc.flatten(window_length=401)
        bls = flat.to_periodogram(method="bls", period=np.linspace(0.5, 18.0, 3500))
        period_d = float(bls.period_at_max_power.value)
        t0_btjd = float(bls.transit_time_at_max_power.value)
        dur_d = max(0.04, float(bls.duration_at_max_power.value))
    if dur_d is None:
        dur_d = max(0.04, min(0.2, 0.05 * period_d))

    t = np.asarray(tpf.time.value, dtype=float)
    flux_cube = np.asarray(tpf.flux.value, dtype=float)  # (N, H, W)
    # คำนวณ phase ในช่วง [-P/2, +P/2]
    phase = ((t - t0_btjd + 0.5 * period_d) % period_d) - 0.5 * period_d
    in_mask = np.isfinite(phase) & (np.abs(phase) <= 0.45 * dur_d)
    oot_mask = np.isfinite(phase) & (np.abs(phase) >= 0.85 * dur_d) & (np.abs(phase) <= max(2.5 * dur_d, 0.25))

    if np.sum(in_mask) < 5 or np.sum(oot_mask) < 15:
        return {"status": "too_few_frames", "n_in": int(np.sum(in_mask)), "n_oot": int(np.sum(oot_mask))}

    img_oot = np.nanmedian(flux_cube[oot_mask], axis=0)
    img_in = np.nanmedian(flux_cube[in_mask], axis=0)
    img_diff = img_oot - img_in  # พิกเซลที่ "แสงหายไป" ตอนเกิดหลุมจะสว่างเด่นขึ้นมา

    # หาพิกัดพิกเซลจริงของดาวเป้าหมายจาก WCS (fallback เป็นจุดสว่างสุดใน aperture)
    try:
        coord = SkyCoord(tpf.ra * u.deg, tpf.dec * u.deg)
        tx, ty = tpf.wcs.world_to_pixel(coord)
        tx, ty = float(tx), float(ty)
    except Exception:
        by, bx = np.unravel_index(int(np.nanargmax(img_oot)), img_oot.shape)
        tx, ty = _subpixel_centroid(img_oot, by, bx, r=1)

    # หาตำแหน่งจุดศูนย์กลางของแสงที่หายไปใน Difference Image
    dy_pk, dx_pk = np.unravel_index(int(np.nanargmax(np.nan_to_num(img_diff, nan=-1e9))), img_diff.shape)
    diff_x, diff_y = _subpixel_centroid(img_diff, dy_pk, dx_pk, r=1)
    diff_offset_px = float(np.hypot(diff_x - tx, diff_y - ty))
    diff_offset_arcsec = diff_offset_px * TESS_PIXSCALE_ARCSEC

    # คำนวณ Flux-Weighted Centroid Shift ทีละเฟรม (In-Transit vs Out-of-Transit)
    ap = tpf.pipeline_mask
    if ap is None or np.sum(ap) < 3:
        ap = np.ones(img_oot.shape, dtype=bool)
    yy, xx = np.mgrid[0:img_oot.shape[0], 0:img_oot.shape[1]]
    cx_all, cy_all = [], []
    for k in range(len(t)):
        fr = np.where(ap, np.maximum(np.nan_to_num(flux_cube[k], nan=0.0), 0.0), 0.0)
        s = float(np.sum(fr))
        if s > 0:
            cx_all.append(float(np.sum(xx * fr) / s))
            cy_all.append(float(np.sum(yy * fr) / s))
        else:
            cx_all.append(np.nan)
            cy_all.append(np.nan)
    cx_all = np.asarray(cx_all, dtype=float)
    cy_all = np.asarray(cy_all, dtype=float)

    oot_cx, oot_cy = cx_all[oot_mask], cy_all[oot_mask]
    in_cx, in_cy = cx_all[in_mask], cy_all[in_mask]
    oot_cx, oot_cy = oot_cx[np.isfinite(oot_cx)], oot_cy[np.isfinite(oot_cy)]
    in_cx, in_cy = in_cx[np.isfinite(in_cx)], in_cy[np.isfinite(in_cy)]

    dcx = float(np.mean(in_cx) - np.mean(oot_cx))
    dcy = float(np.mean(in_cy) - np.mean(oot_cy))
    shift_px = float(np.hypot(dcx, dcy))
    err_x = float(np.sqrt(np.var(in_cx) / max(len(in_cx), 1) + np.var(oot_cx) / max(len(oot_cx), 1)))
    err_y = float(np.sqrt(np.var(in_cy) / max(len(in_cy), 1) + np.var(oot_cy) / max(len(oot_cy), 1)))
    shift_err = max(float(np.hypot(err_x, err_y)), 1e-5)
    shift_sigma = shift_px / shift_err

    # เกณฑ์ตัดสินระดับ NASA DV
    if diff_offset_px >= 0.60 or shift_sigma >= 4.5:
        verdict = "OFF-TARGET / BLEND (แสงรั่วจากดาวข้างเคียง!)"
        is_on_target = False
    elif diff_offset_px >= 0.40 or shift_sigma >= 3.0:
        verdict = "AMBIGUOUS / CROWDED (ก้ำกึ่ง — ดาวข้างเคียงหนาแน่น)"
        is_on_target = False
    else:
        verdict = "ON-TARGET (ผ่าน! แสงตกที่ตัวดาวเป้าหมายจริง)"
        is_on_target = True

    if plot_path:
        plt.rcParams.update({
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "axes.edgecolor": "#111111",
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        })
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 4.0), facecolor="#ffffff")

        # Panel 1: Out-of-Transit Mean Image
        ax1.imshow(np.log10(np.maximum(img_oot, 1.0)), origin="lower", cmap="gray_r")
        ax1.plot(tx, ty, "+", color="#b91c1c", markersize=11, markeredgewidth=1.8, label="Target TIC")
        ax1.set_title("Out-of-Transit (log Flux)", color="#111111", fontsize=10)
        ax1.set_xlabel("CCD Column (px)", fontsize=9)
        ax1.set_ylabel("CCD Row (px)", fontsize=9)
        ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#ffffff")

        # Panel 2: Difference Image (Out - In)
        vmax = np.nanpercentile(np.abs(img_diff), 99)
        ax2.imshow(img_diff, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax2.plot(tx, ty, "+", color="#111111", markersize=11, markeredgewidth=1.8, label="Target TIC")
        ax2.plot(diff_x, diff_y, "x", color="#b91c1c", markersize=10, markeredgewidth=2.0, label="Dip Peak")
        ax2.set_title(f"Difference Image (Offset={diff_offset_px:.2f} px)", color="#111111", fontsize=10)
        ax2.set_xlabel("CCD Column (px)", fontsize=9)
        ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#ffffff")

        # Panel 3: Centroid Shift Scatter
        mx, my = float(np.mean(oot_cx)), float(np.mean(oot_cy))
        ax3.scatter((oot_cx - mx) * 1000, (oot_cy - my) * 1000, s=8, alpha=0.35, color="#9ca3af", label="Out-of-Transit")
        ax3.scatter((in_cx - mx) * 1000, (in_cy - my) * 1000, s=16, alpha=0.85, color="#b91c1c", label="In-Transit")
        ax3.axhline(0, color="#666666", ls="--", lw=0.8)
        ax3.axvline(0, color="#666666", ls="--", lw=0.8)
        ax3.set_title(f"Centroid Shift ({shift_sigma:.1f}σ)", color="#111111", fontsize=10)
        ax3.set_xlabel("ΔCol (millipixels)", fontsize=9)
        ax3.set_ylabel("ΔRow (millipixels)", fontsize=9)
        ax3.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#ffffff")

        tag_en = "ON-TARGET" if is_on_target else "OFF-TARGET / CROWDED"
        fig.suptitle(f"{tic_id} — TESS Pixel-Level Centroid Vetting [{tag_en}] | P={period_d:.3f} d", fontsize=11, color="#111111")
        plt.tight_layout()
        plt.savefig(plot_path, dpi=160, facecolor="#ffffff")
        plt.close(fig)

    return {
        "status": "ok",
        "tic_id": tic_id,
        "period_d": period_d,
        "diff_offset_px": round(diff_offset_px, 3),
        "diff_offset_arcsec": round(diff_offset_arcsec, 1),
        "shift_px": round(shift_px, 5),
        "shift_sigma": round(shift_sigma, 2),
        "is_on_target": is_on_target,
        "verdict": verdict,
        "plot_path": plot_path,
    }
