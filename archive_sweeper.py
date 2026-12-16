import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.mast import Catalogs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from watchdog_hunt import fetch_latest_ztf_alerts, check_transit_flatness
from identifier import identify_sky_object
from discovery_engine import (
    get_star_profile,
    query_nasa_known_planets,
    classify_planet_type,
    estimate_teq_hz,
)
from exoplanet_hunter import ExoplanetHunter
from notifier import send_alert

STATE_PATH = os.path.join(BASE_DIR, "sweep_state.json")


def build_sky_grid():
    """สร้างตารางพิกัดกวาดทั่วท้องฟ้า เริ่มจากโซน TESS CVZ ใต้ -> เหนือ -> แถบสุริยวิถี"""
    grid = []
    for dec in [-66.5, -64.5, -68.5, 66.5, 64.5, 0.0, -20.0, 20.0, -40.0, 40.0]:
        for ra in range(0, 360, 4):
            grid.append((float(ra), float(dec)))
    return grid


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "grid_index": 0,
        "total_scanned": 0,
        "total_alerts": 0,
        "scanned_tics": [],
        "last_run_utc": None,
    }


def save_state(state):
    # เก็บประวัติ TIC สูงสุด 50,000 รายการล่าสุดเพื่อไม่ให้ไฟล์ใหญ่เกินไป
    state["scanned_tics"] = state["scanned_tics"][-50000:]
    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def run_archive_sweep(batch_stars: int = 12, ztf_limit: int = 5):
    state = load_state()
    grid = build_sky_grid()
    scanned_set = set(state["scanned_tics"])

    alerts_dir = os.path.join(BASE_DIR, "alerts")
    os.makedirs(alerts_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")

    found_alerts = []
    report_lines = [
        f"# 🌌 Sky Planet Hunter — Archive Sweep Report ({ts} UTC)",
        f"- **ความคืบหน้าสะสม:** สแกนไปแล้ว `{state['total_scanned']}` ดวง | กริดช่องที่ `{state['grid_index']}/{len(grid)}`",
        "",
    ]

    # --- 1) ตรวจ ZTF Nightly Stream ---
    ztf_items = fetch_latest_ztf_alerts(limit=ztf_limit)
    for obj in ztf_items:
        oid = obj.get("oid", "Unknown")
        ra, dec, lastmjd = obj.get("meanra"), obj.get("meandec"), obj.get("lastmjd")
        if ra is None or dec is None:
            continue
        ident = identify_sky_object(float(ra), float(dec), mjd=float(lastmjd) if lastmjd else None, radius_arcsec=10.0)
        if not ident["solar_system"] and not ident["ned"] and not ident["stars"]:
            t_str = Time(float(lastmjd), format="mjd").iso[:16] if lastmjd else "N/A"
            msg = f"- **🚨 [ZTF UNCATALOGUED] `{oid}`** (`{t_str} UTC`) | `RA={ra:.4f}, Dec={dec:.4f}` | {ident['summary']}"
            found_alerts.append(msg)

    # --- 2) กวาดคลัง NASA TESS ต่อจากจุดเดิม ---
    eh = ExoplanetHunter()
    scanned_this_run = 0
    attempts = 0

    while scanned_this_run < batch_stars and attempts < 8:
        idx = state["grid_index"] % len(grid)
        ra_c, dec_c = grid[idx]
        attempts += 1
        print(f"[Grid #{idx}] กำลังดึงดาวในช่อง RA={ra_c}, Dec={dec_c} ...")

        try:
            coord = SkyCoord(ra=ra_c * u.deg, dec=dec_c * u.deg, frame="icrs")
            tbl = Catalogs.query_criteria(
                coordinates=coord,
                radius=0.5 * u.deg,
                catalog="Tic",
                Tmag=[6.0, 11.8],
                rad=[0.12, 1.25],
            )
        except Exception as e:
            print(f"  ข้ามช่องนี้ชั่วคราว (MAST error): {e}")
            state["grid_index"] = (idx + 1) % len(grid)
            continue

        if tbl is None or len(tbl) == 0:
            state["grid_index"] = (idx + 1) % len(grid)
            continue

        exhausted_tile = True
        for row in tbl:
            if scanned_this_run >= batch_stars:
                exhausted_tile = False
                break
            tic_num = int(row["ID"])
            if tic_num in scanned_set:
                continue

            scanned_set.add(tic_num)
            state["scanned_tics"].append(tic_num)
            state["total_scanned"] += 1
            scanned_this_run += 1
            star = f"TIC {tic_num}"

            try:
                profile = get_star_profile(star)
                nasa_data = query_nasa_known_planets(profile["ra"], profile["dec"], profile["tic_id"])
                if nasa_data["confirmed"] or nasa_data["tois"]:
                    print(f"  - {star}: มีข้อมูลใน NASA แล้ว (ข้าม)")
                    continue

                fetched = eh.fetch_tess_lightcurve(star)
                lc = fetched[0] if isinstance(fetched, tuple) else fetched
                if lc is None or len(lc) < 100:
                    continue

                res = eh.search_transit_bls(lc, min_period=0.8, max_period=15.0)
                p = float(res["period_days"])
                t0 = res["t0"]
                dur_d = float(res.get("duration_hours", 1.5)) / 24.0
                is_clean, snr, folded = check_transit_flatness(lc, p, t0, dur_d)

                if is_clean:
                    depth = float(res.get("depth", 0.0))
                    r_earth = np.sqrt(max(depth, 0.0)) * profile["rad_sun"] * 109.076
                    a_au, teq_k, hz = estimate_teq_hz(p, profile["rad_sun"], profile["mass_sun"], profile["teff_k"])
                    ptype = classify_planet_type(r_earth)

                    img_name = f"sweep_{tic_num}_{ts}.png"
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
                    ax.set_title(f"CANDIDATE: {star} • P={p:.4f} d • SNR={snr:.1f}", color="#ffffff")
                    ax.tick_params(colors="#94a3b8")
                    plt.tight_layout()
                    plt.savefig(img_path, dpi=130, facecolor="#060913")
                    plt.close(fig)

                    state["total_alerts"] += 1
                    dist_s = f"{profile['dist_ly']:.1f} ปีแสง" if profile["dist_ly"] else "ไม่ทราบระยะ"
                    msg = (
                        f"- **🚨 [NEW TESS CANDIDATE] `{star}`** ({profile['star_type']}, กลุ่มดาว `{profile['constellation']}`, ห่าง `{dist_s}`)\n"
                        f"  ↳ คาบ `{p:.4f}` วัน (`SNR={snr:.1f}`) | **{ptype}** (`~{r_earth:.2f} R_earth`) | อุณหภูมิ `{teq_k:.0f} K` → **{hz}**\n"
                        f"  ↳ ภาพกราฟสำหรับตรวจด้วยตา: `alerts/{img_name}`"
                    )
                    found_alerts.append(msg)
                    send_alert(f"🚨 Sky Planet Hunter: {star}", msg, image_path=img_path)
                    print(f"  [!!!] พบผู้ต้องสงสัยใหม่: {star} (P={p:.4f}d, SNR={snr:.1f})")
                else:
                    print(f"  - {star}: ปกติ (SNR={snr:.1f})")
            except Exception as e:
                print(f"  - {star}: ข้าม ({e})")

        if exhausted_tile:
            state["grid_index"] = (idx + 1) % len(grid)

    save_state(state)

    if found_alerts:
        report_lines.append("## 🚨 รายการผู้ต้องสงสัยที่ผ่านการคัดกรอง (รอตรวจด้วยตาเปล่า)")
        report_lines.extend(found_alerts)
    else:
        report_lines.append(f"รอบนี้สแกนเพิ่ม `{scanned_this_run}` ดวง (สะสม `{state['total_scanned']}` ดวง) — ยังไม่พบสัญญาณที่ผ่านเกณฑ์")

    report_md = "\n".join(report_lines) + "\n"
    with open(os.path.join(BASE_DIR, "LATEST_ALERT.md"), "w", encoding="utf-8") as f:
        f.write(report_md)

    flag_path = os.path.join(BASE_DIR, ".alert_triggered")
    if found_alerts:
        with open(flag_path, "w") as f:
            f.write("1")
    elif os.path.exists(flag_path):
        os.remove(flag_path)

    print("\n" + report_md)


if __name__ == "__main__":
    n = int(os.getenv("SWEEP_BATCH", "12"))
    run_archive_sweep(batch_stars=n, ztf_limit=5)
