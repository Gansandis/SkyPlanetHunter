import os
import sys
import requests
import numpy as np
from astropy.coordinates import SkyCoord, get_constellation
import astropy.units as u
from astroquery.mast import Catalogs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from exoplanet_hunter import ExoplanetHunter

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"


def classify_star_type(teff_k):
    if teff_k is None or not np.isfinite(teff_k):
        return "ไม่ทราบชนิดสเปกตรัม"
    t = float(teff_k)
    if t >= 30000:
        return "ดาวฤกษ์สีน้ำเงินยักษ์ (O-type)"
    if t >= 10000:
        return "ดาวฤกษ์สีน้ำเงิน-ขาว (B-type)"
    if t >= 7500:
        return "ดาวฤกษ์สีขาวร้อน (A-type)"
    if t >= 6000:
        return "ดาวฤกษ์สีขาว-เหลือง (F-type)"
    if t >= 5200:
        return "ดาวฤกษ์คล้ายดวงอาทิตย์ (G-type)"
    if t >= 3700:
        return "ดาวแคระสีส้ม (K-type)"
    return "ดาวแคระแดง (M-dwarf)"


def classify_planet_type(r_earth):
    if r_earth < 1.25:
        return "ดาวเคราะห์หินขนาดใกล้โลก (Earth-sized)"
    if r_earth < 2.0:
        return "ซูเปอร์เอิร์ธ (Super-Earth)"
    if r_earth < 4.0:
        return "มินิเนปจูน (Mini-Neptune)"
    if r_earth < 8.0:
        return "ดาวเคราะห์ก๊าซขนาดเนปจูน (Neptune-like)"
    return "ดาวเคราะห์ก๊าซยักษ์ (Jupiter-like)"


def get_star_profile(target_name: str) -> dict:
    """ดึงข้อมูลจริงของดาวฤกษ์จาก NASA MAST TESS Input Catalog (TIC)"""
    info = {
        "query": target_name,
        "tic_id": None,
        "ra": None,
        "dec": None,
        "constellation": "ไม่ทราบ",
        "dist_ly": None,
        "teff_k": 5778.0,
        "rad_sun": 1.0,
        "mass_sun": 1.0,
        "tmag": None,
        "star_type": "ไม่ทราบชนิดสเปกตรัม",
    }
    try:
        tbl = Catalogs.query_object(target_name, radius=0.01 * u.deg, catalog="Tic")
        if tbl is None or len(tbl) == 0:
            return info
        row = tbl[0]
        info["tic_id"] = int(row["ID"])
        info["ra"] = float(row["ra"])
        info["dec"] = float(row["dec"])
        coord = SkyCoord(ra=info["ra"] * u.deg, dec=info["dec"] * u.deg, frame="icrs")
        info["constellation"] = get_constellation(coord)

        if np.isfinite(row["d"]):
            info["dist_ly"] = float(row["d"]) * 3.26156
        if np.isfinite(row["Teff"]):
            info["teff_k"] = float(row["Teff"])
        if np.isfinite(row["rad"]):
            info["rad_sun"] = float(row["rad"])
        if np.isfinite(row["mass"]):
            info["mass_sun"] = float(row["mass"])
        if np.isfinite(row["Tmag"]):
            info["tmag"] = float(row["Tmag"])

        info["star_type"] = classify_star_type(info["teff_k"])
    except Exception as e:
        info["error"] = str(e)
    return info


def query_nasa_known_planets(ra_deg: float, dec_deg: float, tic_id: int = None) -> dict:
    """เช็กทั้งดาวเคราะห์ที่ NASA ยืนยันแล้ว (pscomppars) และรายการผู้ต้องสงสัย TESS (toi)"""
    confirmed, tois = [], []
    if ra_deg is not None and dec_deg is not None:
        q_conf = (
            "SELECT pl_name, hostname, disc_year, discoverymethod, pl_orbper, pl_rade "
            "FROM pscomppars "
            f"WHERE ra BETWEEN {ra_deg - 0.02} AND {ra_deg + 0.02} "
            f"AND dec BETWEEN {dec_deg - 0.02} AND {dec_deg + 0.02}"
        )
        try:
            r = requests.get(NASA_TAP_URL, params={"query": q_conf, "format": "json"}, timeout=20)
            if r.ok:
                confirmed = r.json()
        except Exception:
            pass

    if tic_id is not None:
        try:
            tic_num = int(str(tic_id).replace("TIC", "").strip())
            q_toi = f"SELECT toi, tid, tfopwg_disp, pl_orbper, pl_rade FROM toi WHERE tid={tic_num}"
            r = requests.get(NASA_TAP_URL, params={"query": q_toi, "format": "json"}, timeout=20)
            if r.ok:
                tois = r.json()
        except Exception:
            pass

    return {"confirmed": confirmed, "tois": tois, "toi": tois}


def check_nasa_archive(ra_deg: float, dec_deg: float, tic_id=None) -> dict:
    """Alias for query_nasa_known_planets supporting numeric or 'TIC ...' strings."""
    return query_nasa_known_planets(ra_deg, dec_deg, tic_id)


def match_period_in_nasa(period_days: float, nasa_data: dict, tol: float = 0.025):
    """เช็กคาบโคจร: เทียบ 1.0x ให้ครบทุกดวงก่อน แล้วค่อยเทียบฮาร์มอนิก 2.0x / 0.5x"""
    def is_mult(p_obs, p_ref, mult):
        if p_ref is None or not np.isfinite(p_ref) or p_ref <= 0:
            return False
        return abs(p_obs - p_ref * mult) / (p_ref * mult) <= tol

    for mult in (1.0, 2.0, 0.5):
        tag_m = "" if mult == 1.0 else f" [ฮาร์มอนิก {mult}x]"
        for c in nasa_data.get("confirmed", []):
            if is_mult(period_days, c.get("pl_orbper"), mult):
                return "CONFIRMED", f"{c.get('pl_name')} (ค้นพบปี {c.get('disc_year')}, คาบจริง {c.get('pl_orbper'):.4f} วัน){tag_m}"
        for t in nasa_data.get("tois", []):
            if is_mult(period_days, t.get("pl_orbper"), mult):
                disp = t.get("tfopwg_disp", "PC")
                return "TOI_CANDIDATE", f"TOI-{t.get('toi')} (สถานะ NASA: {disp}, คาบ {t.get('pl_orbper'):.4f} วัน){tag_m}"

    return "UNCATALOGUED", "ยังไม่พบในฐานข้อมูล NASA Confirmed และ TESS TOI!"


def estimate_teq_hz(period_days, r_star, m_star, t_star):
    p_yr = period_days / 365.25
    a_au = (max(0.08, m_star) * (p_yr ** 2)) ** (1.0 / 3.0)
    r_au = r_star * 0.00465047
    teq_k = t_star * np.sqrt(r_au / (2.0 * a_au)) * ((1.0 - 0.3) ** 0.25)
    if 180.0 <= teq_k <= 310.0:
        hz = "Habitable Zone (เขตเอื้อต่อสิ่งมีชีวิต)"
    elif teq_k > 310.0:
        hz = "ร้อนเกินไป (Inner Zone)"
    else:
        hz = "เย็นเกินไป (Outer Zone)"
    return a_au, teq_k, hz


def analyze_star_system(target_name: str, max_planets: int = 3, min_p: float = 0.8, max_p: float = 15.0):
    """วิเคราะห์ระบบดาวครบวงจร: ดึงประวัติดาว + ล่าดาวเคราะห์ + เช็กว่าเคยถูกค้นพบหรือยัง"""
    profile = get_star_profile(target_name)
    nasa_data = query_nasa_known_planets(profile["ra"], profile["dec"], profile["tic_id"])

    dist_str = f"{profile['dist_ly']:.1f} ปีแสง" if profile["dist_ly"] else "ไม่ทราบระยะทาง"
    print(f"==================================================")
    print(f"ระบบดาวฤกษ์: {target_name} (TIC {profile['tic_id']})")
    print(f"  - ชนิดดาวฤกษ์ : {profile['star_type']} (T = {profile['teff_k']:.0f} K, R = {profile['rad_sun']:.2f} R_sun)")
    print(f"  - ตำแหน่ง     : กลุ่มดาว {profile['constellation']} | ห่างจากโลก {dist_str}")
    print(f"  - ฐานข้อมูล NASA: ยืนยันแล้ว {len(nasa_data['confirmed'])} ดวง | รายการ TOI {len(nasa_data['tois'])} ดวง")

    eh = ExoplanetHunter()
    fetched = eh.fetch_tess_lightcurve(target_name)
    lc = fetched[0] if isinstance(fetched, tuple) else fetched
    if lc is None or len(lc) < 50:
        print("  -> ไม่พบข้อมูลกราฟแสง TESS")
        return []

    work_lc = lc
    findings = []
    for i in range(max_planets):
        res = eh.search_transit_bls(work_lc, min_period=min_p, max_period=max_p)
        p = float(res["period_days"])
        t0 = res.get("t0", 0.0)
        dur_d = float(res.get("duration_hours", res.get("duration_hr", 1.5))) / 24.0
        depth = float(res["depth"]) if "depth" in res else float(res.get("depth_pct", 0.0)) / 100.0

        # คำนวณ Transit SNR จริงจากจุดในหลุม transit เทียบกับ scatter นอกหลุม
        folded = work_lc.fold(period=p, epoch_time=t0)
        in_tr = np.abs(folded.time.value) <= (0.5 * dur_d)
        n_in = int(np.sum(in_tr))
        out_flux = folded.flux.value[~in_tr]
        sigma_out = float(np.nanstd(out_flux)) if len(out_flux) > 10 else 1e-3
        transit_snr = (depth / max(sigma_out, 1e-6)) * np.sqrt(max(n_in, 1))

        if transit_snr < 6.5:
            print(f"  -> ไม่พบสัญญาณ Transit ที่ชัดเจน (SNR สูงสุดแค่ {transit_snr:.1f} < 6.5 — คาดว่าเป็น Noise)")
            break

        r_earth = np.sqrt(max(depth, 0.0)) * profile["rad_sun"] * 109.076
        a_au, teq_k, hz = estimate_teq_hz(p, profile["rad_sun"], profile["mass_sun"], profile["teff_k"])
        ptype = classify_planet_type(r_earth)
        status, detail = match_period_in_nasa(p, nasa_data)

        tag = "[NEW CANDIDATE!]" if status == "UNCATALOGUED" else f"[{status}]"
        print(f"  Planet #{i+1} {tag}: คาบ {p:.4f} วัน (SNR={transit_snr:.1f}) | {ptype} (~{r_earth:.2f} R_earth)")
        print(f"     -> ระยะวงโคจร {a_au:.3f} AU | อุณหภูมิ {teq_k:.0f} K ({teq_k-273.15:+.0f}°C) | {hz}")
        print(f"     -> เทียบฐานข้อมูล NASA: {detail}")

        findings.append({
            "target": target_name, "tic_id": profile["tic_id"], "period": p,
            "r_earth": r_earth, "ptype": ptype, "teq_k": teq_k, "hz": hz,
            "status": status, "detail": detail, "depth_pct": depth * 100.0,
        })
        if i < max_planets - 1:
            work_lc = ExoplanetHunter.mask_planet(work_lc, res)
    return findings


if __name__ == "__main__":
    # 1) ทดสอบกับระบบที่มีดาวเคราะห์จริงเพื่อเช็กความแม่นยำในการดึงประวัติ + เทียบ NASA
    analyze_star_system("L 98-59", max_planets=3, min_p=1.5, max_p=10.0)

    # 2) ลองล่าดาวแคระแดงใกล้โลกที่ยังไม่มีดาวเคราะห์ยืนยันในฐานข้อมูล NASA (Unexplored Stars)
    print("\n\n>>> เริ่มโหมดล่าจริง: สแกนดาวฤกษ์ใกล้โลกที่ยังไม่มีดาวเคราะห์ยืนยัน <<<")
    unexplored_targets = ["Gliese 1", "GJ 1002", "Ross 248"]
    for star in unexplored_targets:
        analyze_star_system(star, max_planets=1, min_p=0.8, max_p=12.0)
