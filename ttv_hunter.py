import os
import warnings
import requests
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.stats import chi2
import lightkurve as lk

warnings.filterwarnings("ignore")

NASA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def fetch_known_planet_ephem(hostname: str):
    """ดึงค่าวงโคจร (P, T0, duration, TIC) จาก NASA Exoplanet Archive (ใช้ astroquery + fallback)"""
    rows = []
    try:
        from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
        tbl = NasaExoplanetArchive.query_criteria(
            table="pscomppars",
            select="pl_name,hostname,tic_id,pl_orbper,pl_tranmid,pl_trandur",
            where=f"hostname like '{hostname}%' and pl_orbper is not null and pl_tranmid is not null",
        )
        for row in tbl:
            rows.append({k: row[k] for k in tbl.colnames})
    except Exception:
        q = (
            "select pl_name,hostname,tic_id,pl_orbper,pl_tranmid,pl_trandur "
            f"from pscomppars where hostname like '{hostname}%' "
            "and pl_orbper is not null and pl_tranmid is not null"
        )
        headers = {"User-Agent": "SkyPlanetHunter/1.0 (Astronomy Research; astroquery)"}
        r = requests.get(NASA_TAP, params={"query": q, "format": "json"}, headers=headers, timeout=20)
        r.raise_for_status()
        rows = r.json()

    out = []
    for row in rows:
        t0 = float(row["pl_tranmid"])
        if t0 > 2400000.0:
            t0 -= 2457000.0  # แปลง BJD -> TESS BTJD
        dur_val = row.get("pl_trandur")
        dur_hr = float(dur_val) if (dur_val is not None and np.isfinite(float(dur_val))) else 2.5
        out.append({
            "pl_name": str(row["pl_name"]),
            "hostname": str(row["hostname"]),
            "tic_id": str(row.get("tic_id") or hostname),
            "period_d": float(row["pl_orbper"]),
            "t0_btjd": t0,
            "dur_d": max(0.03, dur_hr / 24.0),
        })
    return out


def _measure_single_transit(t, f, t_pred, dur_d):
    """วัดจุดกึ่งกลางการผ่านหน้า (T_obs) ของรอบเดียวด้วย Box/Trapezoid Matched Fit"""
    half_win = max(2.5 * dur_d, 0.15)
    m = np.isfinite(t) & np.isfinite(f) & (np.abs(t - t_pred) <= half_win)
    if np.sum(m) < 25:
        return None
    tw, fw = t[m], f[m]
    # ปรับฐานแสงเฉพาะช่วงรอบนั้นให้เรียบ (local linear detrend จากจุดนอกหลุม)
    oot = np.abs(tw - t_pred) > 0.75 * dur_d
    if np.sum(oot) < 10:
        return None
    poly = np.polyfit(tw[oot] - t_pred, fw[oot], 1)
    fw = fw / np.polyval(poly, tw - t_pred)
    sigma = float(np.nanmedian(np.abs(fw[oot] - 1.0)) * 1.4826)
    if not np.isfinite(sigma) or sigma <= 0:
        return None

    # ค้นหา T_obs ในช่วง +-0.12 วัน (ราว +-170 นาที)
    search_span = min(0.15, max(0.06, 1.2 * dur_d))

    def loss(tc):
        in_tr = np.abs(tw - tc) <= 0.5 * dur_d
        if np.sum(in_tr) < 5:
            return 1e9
        depth = 1.0 - float(np.nanmedian(fw[in_tr]))
        if depth <= 0:
            return 1e9
        model = np.where(in_tr, 1.0 - depth, 1.0)
        return float(np.sum(((fw - model) / sigma) ** 2))

    # สแกนหยาบก่อนเพื่อกันติด local minimum
    grid = np.linspace(t_pred - search_span, t_pred + search_span, 61)
    vals = [loss(g) for g in grid]
    best_i = int(np.argmin(vals))
    if vals[best_i] >= 1e8:
        return None
    lo = grid[max(0, best_i - 2)]
    hi = grid[min(len(grid) - 1, best_i + 2)]
    res = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
    t_obs = float(res.x)

    in_tr = np.abs(tw - t_obs) <= 0.5 * dur_d
    n_in = int(np.sum(in_tr))
    if n_in < 5:
        return None
    depth = 1.0 - float(np.nanmedian(fw[in_tr]))
    snr_single = (depth / sigma) * np.sqrt(n_in)
    if snr_single < 4.0:
        return None

    # ประมาณค่าความคลาดเคลื่อน sigma_T (Carter et al. 2008 approximation)
    dt_med = float(np.nanmedian(np.diff(np.sort(tw))))
    t_err_d = max(dt_med * 0.5, (dur_d / (2.0 * max(snr_single, 1.0))) * 0.6)
    return {
        "t_obs": t_obs,
        "t_err_d": t_err_d,
        "depth": depth,
        "snr": float(snr_single),
    }


def analyze_ttv(tic_id: str, period_d: float, t0_btjd: float, dur_d: float, max_sectors: int = 8, plot_path: str = None, preloaded_lcc=None):
    """วิเคราะห์ TTV (O-C) จาก TESS Light Curves หลาย Sector"""
    lcc = preloaded_lcc
    if lcc is None:
        sr = lk.search_lightcurve(tic_id, mission="TESS", author="SPOC", exptime=120)
        if len(sr) == 0:
            sr = lk.search_lightcurve(tic_id, mission="TESS", author="SPOC")
        if len(sr) == 0:
            return {"status": "no_data", "n_transits": 0}

        lcc = sr[:max_sectors].download_all()
        if lcc is None or len(lcc) == 0:
            return {"status": "download_failed", "n_transits": 0}
    lc = lcc.stitch().remove_nans()
    t = np.asarray(lc.time.value, dtype=float)
    from astropy.time import Time
    t_first_utc = Time(float(np.nanmin(t)) + 2457000.0, format='jd').iso[:10]
    t_last_utc = Time(float(np.nanmax(t)) + 2457000.0, format='jd').iso[:10]
    n_sec_used = len(lcc)
    f = np.asarray(lc.flux.value, dtype=float)

    e_min = int(np.floor((np.min(t) - t0_btjd) / period_d))
    e_max = int(np.ceil((np.max(t) - t0_btjd) / period_d))

    epochs, t_obs_list, t_err_list, snrs = [], [], [], []
    for ep in range(e_min, e_max + 1):
        t_pred = t0_btjd + ep * period_d
        if t_pred < np.min(t) or t_pred > np.max(t):
            continue
        m_res = _measure_single_transit(t, f, t_pred, dur_d)
        if m_res is not None:
            epochs.append(ep)
            t_obs_list.append(m_res["t_obs"])
            t_err_list.append(m_res["t_err_d"])
            snrs.append(m_res["snr"])

    n_tr = len(epochs)
    if n_tr < 5:
        return {"status": "too_few_transits", "n_transits": n_tr}

    epochs = np.asarray(epochs, dtype=float)
    t_obs_arr = np.asarray(t_obs_list, dtype=float)
    t_err_arr = np.asarray(t_err_list, dtype=float)

    # Fit เส้นตรงแบบถ่วงน้ำหนัก (Weighted Linear Ephemeris) เพื่อตัดความคลาดเคลื่อนของคาบ P เดิม
    w = 1.0 / np.maximum(t_err_arr, 1e-4)
    slope, intercept = np.polyfit(epochs, t_obs_arr, 1, w=w)
    t_lin = intercept + slope * epochs
    oc_min = (t_obs_arr - t_lin) * 1440.0
    err_min = t_err_arr * 1440.0

    dof = max(1, n_tr - 2)
    chi2_val = float(np.sum((oc_min / err_min) ** 2))
    red_chi2 = chi2_val / dof
    p_val = float(chi2.sf(chi2_val, dof))
    rms_min = float(np.sqrt(np.mean(oc_min ** 2)))
    max_amp_min = float(np.max(np.abs(oc_min)))
    is_ttv_candidate = (red_chi2 >= 3.0) and (p_val < 0.001) and (max_amp_min >= 5.0)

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
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
        })
        fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor="#ffffff")
        ax.set_facecolor("#ffffff")
        ax.grid(True, which="major", color="#e5e7eb", linewidth=0.6)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9, zorder=1)
        ax.errorbar(
            epochs, oc_min, yerr=err_min,
            fmt="o", color="#111111", mfc="#111111", mec="#111111",
            ecolor="#333333", elinewidth=1.0, capsize=2.5, markersize=4.8, zorder=3,
            label="Measured TESS Transit"
        )
        ax.set_title(f"{tic_id} — Transit Timing Variations (O − C)", color="#111111", fontsize=11, pad=8)
        ax.set_xlabel("Transit Epoch", color="#111111", fontsize=10)
        ax.set_ylabel("O − C (minutes)", color="#111111", fontsize=10)
        ax.tick_params(colors="#111111", labelsize=9)
        info_txt = (
            f"$P = {slope:.5f}$ d\n"
            f"$\\mathrm{{Amp}} = {max_amp_min:.1f}$ min\n"
            f"$\\chi^2_\\nu = {red_chi2:.2f}$ ($N={n_tr}$)"
        )
        ax.text(
            0.03, 0.95, info_txt, transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5, color="#111111",
            bbox=dict(facecolor="#ffffff", edgecolor="#cccccc", boxstyle="square,pad=0.35")
        )
        ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=8.5)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=160, facecolor="#ffffff")
        plt.close(fig)

    return {
        "status": "ok",
        "tic_id": tic_id,
        "n_transits": n_tr,
        "fitted_period_d": float(slope),
        "rms_min": rms_min,
        "max_amp_min": max_amp_min,
        "red_chi2": red_chi2,
        "p_value": p_val,
        "is_ttv_candidate": bool(is_ttv_candidate),
        "t_first_utc": t_first_utc,
        "t_last_utc": t_last_utc,
        "n_sectors": n_sec_used,
        "plot_path": plot_path,
    }


def analyze_ttv_from_tic(tic_id: str, max_sectors: int = 8, plot_path: str = None):
    """ค้นหาคาบวงโคจรด้วย BLS จาก TESS โดยตรงแล้ววัด TTV (O-C) โดยไม่ต้องพึ่ง NASA TAP"""
    sr = lk.search_lightcurve(tic_id, mission="TESS", author="SPOC", exptime=120)
    if len(sr) == 0:
        sr = lk.search_lightcurve(tic_id, mission="TESS", author="SPOC")
    if len(sr) == 0:
        return {"status": "no_data", "n_transits": 0}

    lcc = sr[:max_sectors].download_all()
    if lcc is None or len(lcc) == 0:
        return {"status": "download_failed", "n_transits": 0}
    lc = lcc.stitch().remove_nans().normalize()
    flat = lc.flatten(window_length=401)
    bls = flat.to_periodogram(method="bls", period=np.linspace(1.0, 25.0, 4000), frequency_factor=500)
    p_d = float(bls.period_at_max_power.value)
    t0_d = float(bls.transit_time_at_max_power.value)
    dur_d = max(0.04, float(bls.duration_at_max_power.value))
    return analyze_ttv(tic_id, p_d, t0_d, dur_d, max_sectors=max_sectors, plot_path=plot_path, preloaded_lcc=lcc)
