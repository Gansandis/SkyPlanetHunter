import os
import sys
import json
import requests
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from astropy.time import Time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from identifier import identify_sky_object
from discovery_engine import get_star_profile, query_nasa_known_planets, match_period_in_nasa, classify_planet_type, estimate_teq_hz
from exoplanet_hunter import ExoplanetHunter
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs


def fetch_latest_ztf_alerts(limit: int = 5):
    """ดึงเฉพาะ Alert ของจริงจาก ZTF / ALeRCE (กรอง bogus ทิ้ง: คลาส SN, prob >= 0.7, ndet >= 2)"""
    url = "https://api.alerce.online/ztf/v1/objects/"
    params = {
        "classifier": "stamp_classifier",
        "class_name": "SN",
        "ranking": 1,
        "probability": 0.7,
        "ndet": 2,
        "page_size": limit,
        "order_by": "lastmjd",
        "order_mode": "DESC",
    }
    try:
        r = requests.get(url, params=params, timeout=20)
        if not r.ok:
            return []
        data = r.json()
        return data.get("items", data if isinstance(data, list) else [])
    except Exception:
        return []


def check_transit_flatness(lc, p, t0, dur_d):
    """ด่านคัดกรองระดับ NASA: SNR >= 7.0 + Flatness + Odd/Even + Secondary Eclipse Check"""
    folded = lc.fold(period=p, epoch_time=t0)
    phase_d = folded.time.value
    phase_hr = phase_d * 24.0
    flux = folded.flux.value
    in_tr = np.abs(phase_d) <= (0.5 * dur_d)
    out_flux = flux[~in_tr]
    if len(out_flux) < 20 or np.sum(in_tr) < 3:
        return False, 0.0, None

    depth = 1.0 - float(np.nanmedian(flux[in_tr]))
    sigma_out = float(np.nanstd(out_flux))
    snr = (depth / max(sigma_out, 1e-6)) * np.sqrt(int(np.sum(in_tr)))
    if snr < 7.0 or depth <= 0.0003:
        return False, snr, None

    # 1) Flatness Check (ตัดจุดมืดดาวฤกษ์/คลื่นแปรแสง)
    out_mask = ~in_tr & (np.abs(phase_hr) <= 6.0)
    if np.sum(out_mask) > 20:
        out_p95 = float(np.nanpercentile(flux[out_mask], 95))
        out_p50 = float(np.nanmedian(flux[out_mask]))
        if (out_p95 - out_p50) > 0.65 * max(depth, 1e-6):
            return False, snr, None

    # 2) Secondary Eclipse Check (ตัดดาวคู่บังกันที่เฟส +/- 0.5*P)
    sec_mask = np.abs(np.abs(phase_d) - 0.5 * p) <= (0.5 * dur_d)
    if np.sum(sec_mask) >= 3:
        sec_depth = 1.0 - float(np.nanmedian(flux[sec_mask]))
        sec_snr = (sec_depth / max(sigma_out, 1e-6)) * np.sqrt(int(np.sum(sec_mask)))
        if sec_depth > 0.45 * depth and sec_snr > 4.0:
            return False, snr, None

    # 3) Odd vs Even Transit Depth Check (รอบคี่กับรอบคู่ต้องลึกใกล้เคียงกัน)
    try:
        t0_val = float(t0.value) if hasattr(t0, "value") else float(t0)
        t_raw = lc.time.value
        f_raw = lc.flux.value
        phase_raw = ((t_raw - t0_val + 0.5 * p) % p) - 0.5 * p
        cycle = np.round((t_raw - t0_val) / p).astype(int)
        in_raw = np.abs(phase_raw) <= (0.5 * dur_d)
        odd_f = f_raw[in_raw & (cycle % 2 != 0)]
        even_f = f_raw[in_raw & (cycle % 2 == 0)]
        if len(odd_f) >= 3 and len(even_f) >= 3:
            d_odd = 1.0 - float(np.nanmedian(odd_f))
            d_even = 1.0 - float(np.nanmedian(even_f))
            if abs(d_odd - d_even) > 0.55 * max(abs(d_odd), abs(d_even), 1e-6):
                return False, snr, None
    except Exception:
        pass

    return True, snr, folded


def run_watchdog(max_tess_stars: int = 4, ztf_limit: int = 3):
    alerts_dir = os.path.join(BASE_DIR, "alerts")
    os.makedirs(alerts_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    report_lines = [
        f"# 🛰️ Sky Planet Hunter — Automated Watchdog Report ({ts} UTC)",
        "",
    ]
    found_interesting = False

    # --- 1) ZTF / ALeRCE Near Real-Time Nightly Check ---
    ztf_items = fetch_latest_ztf_alerts(limit=ztf_limit)
    report_lines.append(f"## 1. ZTF Nightly Real-Time Stream (พบข้อมูลล่าสุด {len(ztf_items)} รายการ)")
    for obj in ztf_items:
        oid = obj.get("oid", "Unknown")
        ra = obj.get("meanra")
        dec = obj.get("meandec")
        lastmjd = obj.get("lastmjd")
        ndet = obj.get("ndet", 0)
        if ra is None or dec is None:
            continue
        ident = identify_sky_object(float(ra), float(dec), mjd=float(lastmjd) if lastmjd else None, radius_arcsec=10.0)
        t_str = Time(float(lastmjd), format="mjd").iso[:16] if lastmjd else "N/A"
        report_lines.append(f"- **`{oid}`** (ตรวจพบล่าสุด `{t_str} UTC`, `{ndet}` ครั้ง) | `RA={ra:.4f}, Dec={dec:.4f}`")
        report_lines.append(f"  ↳ *จำแนกอัตโนมัติ:* {ident['summary']}")
        if not ident["solar_system"] and not ident["ned"] and not ident["stars"]:
            found_interesting = True
            report_lines.append("  ↳ **🚨 หมายเหตุ:** ยังไม่ปรากฏใน SkyBoT, NASA NED และ MAST TIC!")

    # --- 2) NASA TESS CVZ Automated Scan (พร้อมตัวกรอง Flatness ตัดจุดมืดดาวฤกษ์) ---
    report_lines.append("")
    report_lines.append(f"## 2. NASA TESS CVZ Deep Scan ({max_tess_stars} ดวง)")
    try:
        # สุ่มขยับพิกัดเล็กน้อยในเขต CVZ เพื่อให้แต่ละรอบตรวจดาวชุดใหม่
        ra_c = 90.0 + float(np.random.uniform(-3.0, 3.0))
        dec_c = -66.56 + float(np.random.uniform(-2.0, 2.0))
        coord = SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg, frame="icrs")
        tbl = Catalogs.query_criteria(coordinates=coord, radius=0.35 * u.deg, catalog="Tic", Tmag=[6.0, 11.5], rad=[0.15, 1.2])
        tic_ids = [f"TIC {int(r['ID'])}" for r in tbl[:max_tess_stars]] if tbl is not None else []
    except Exception as e:
        tic_ids = []
        report_lines.append(f"- ข้ามการดึงรายชื่อ MAST ชั่วคราว: `{e}`")

    eh = ExoplanetHunter()
    for star in tic_ids:
        try:
            profile = get_star_profile(star)
            nasa_data = query_nasa_known_planets(profile["ra"], profile["dec"], profile["tic_id"])
            if nasa_data["confirmed"] or nasa_data["tois"]:
                continue  # ข้ามดาวที่ NASA มีข้อมูลแล้ว เน้นล่าเฉพาะดาวที่ยังไม่มีใครเจอ
            fetched = eh.fetch_tess_lightcurve(star)
            lc = fetched[0] if isinstance(fetched, tuple) else fetched
            if lc is None or len(lc) < 100:
                continue
            res = eh.search_transit_bls(lc, min_period=0.8, max_period=15.0)
            p = float(res["period_days"])
            t0 = res["t0"]
            dur_d = float(res.get("duration_hr", res.get("duration_hours", 1.5))) / 24.0
            is_clean, snr, folded = check_transit_flatness(lc, p, t0, dur_d)
            if is_clean:
                found_interesting = True
                depth = float(res.get("depth", 0.0))
                r_earth = np.sqrt(max(depth, 0.0)) * profile["rad_sun"] * 109.076
                a_au, teq_k, hz = estimate_teq_hz(p, profile["rad_sun"], profile["mass_sun"], profile["teff_k"])
                ptype = classify_planet_type(r_earth)

                img_name = f"alert_{star.replace(' ', '_')}_{ts}.png"
                img_path = os.path.join(alerts_dir, img_name)
                phase_hr = folded.time.value * 24.0
                flux = folded.flux.value
                m = np.abs(phase_hr) <= 5.0
                fig, ax = plt.subplots(figsize=(7, 4), facecolor="#060913")
                ax.set_facecolor("#0b1120")
                ax.scatter(phase_hr[m], flux[m], s=5, alpha=0.35, color="#94a3b8")
                bins = np.linspace(-5.0, 5.0, 32)
                bx, by = [], []
                for b0, b1 in zip(bins[:-1], bins[1:]):
                    sel = (phase_hr >= b0) & (phase_hr < b1)
                    if np.sum(sel) > 2:
                        bx.append(0.5 * (b0 + b1))
                        by.append(np.nanmedian(flux[sel]))
                ax.plot(bx, by, "-o", markersize=3, linewidth=2, color="#facc15")
                ax.set_title(f"ALERT: {star} • P={p:.4f} d • SNR={snr:.1f}", color="#ffffff")
                ax.tick_params(colors="#94a3b8")
                plt.tight_layout()
                plt.savefig(img_path, dpi=130, facecolor="#060913")
                plt.close(fig)

                report_lines.append(f"- **🚨 [NEW CANDIDATE] `{star}`** ({profile['star_type']}, กลุ่มดาว `{profile['constellation']}`)")
                report_lines.append(f"  ↳ คาบ `{p:.4f}` วัน (`SNR={snr:.1f}`) | {ptype} (`~{r_earth:.2f} R_earth`) | {hz}")
                report_lines.append(f"  ↳ ภาพกราฟสำหรับตรวจด้วยตา: `alerts/{img_name}`")
            else:
                report_lines.append(f"- `{star}`: ไม่พบสัญญาณ Transit ที่ผ่านเกณฑ์ความเรียบ (SNR={snr:.1f})")
        except Exception as e:
            report_lines.append(f"- `{star}`: ข้ามชั่วคราว (`{e}`)")

    report_md = "\n".join(report_lines) + "\n"
    out_md = os.path.join(BASE_DIR, "LATEST_ALERT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report_md)

    # ส่งสัญญาณบอก GitHub Actions ว่าพบผู้ต้องสงสัยน่าสนใจหรือไม่
    flag_path = os.path.join(BASE_DIR, ".alert_triggered")
    if found_interesting:
        with open(flag_path, "w") as f:
            f.write("1")
    elif os.path.exists(flag_path):
        os.remove(flag_path)

    print(report_md)


if __name__ == "__main__":
    run_watchdog(max_tess_stars=3, ztf_limit=3)
