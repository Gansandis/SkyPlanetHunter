import warnings
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from astropy.time import Time
from astropy.coordinates import get_body_barycentric, get_body_barycentric_posvel

warnings.filterwarnings("ignore")

MU_SUN = 2.959122082855911e-4  # AU^3 / day^2 (IAU Gaussian k^2)
C_AU_DAY = 173.144632674       # Speed of light in AU/day
DEFAULT_RHO_GRID = (0.5, 1.2, 2.2, 3.5, 5.5, 10.0, 18.0, 30.0, 42.0, 55.0, 75.0, 100.0)


def _earth_helio_pos(mjd_arr):
    t = Time(mjd_arr, format="mjd", scale="tdb")
    r_e = get_body_barycentric("earth", t).xyz.to("au").value
    r_s = get_body_barycentric("sun", t).xyz.to("au").value
    return (r_e - r_s).T  # shape (N, 3)


def _earth_helio_posvel(mjd_scalar):
    t = Time(mjd_scalar, format="mjd", scale="tdb")
    re, ve = get_body_barycentric_posvel("earth", t)
    rs, vs = get_body_barycentric_posvel("sun", t)
    r = (re.xyz - rs.xyz).to("au").value
    v = (ve.xyz - vs.xyz).to("au/day").value
    return r, v


def _radec_to_unit(ra_deg, dec_deg):
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], dtype=float)


def _propagate_2body(r0, v0, t0_mjd, target_mjds):
    """แก้สมการแรงโน้มถ่วง 2-Body (DOP853) ไปยังเวลาเป้าหมายทั้งหมด"""
    def rhs(_t, y):
        r = y[:3]
        rmag = np.linalg.norm(r)
        a = -MU_SUN * r / (rmag ** 3)
        return np.concatenate([y[3:], a])

    y0 = np.concatenate([r0, v0])
    out = np.zeros((len(target_mjds), 3), dtype=float)
    for i, tm in enumerate(target_mjds):
        dt = float(tm - t0_mjd)
        if abs(dt) < 1e-9:
            out[i] = r0
            continue
        sol = solve_ivp(rhs, (0.0, dt), y0, method="DOP853", rtol=1e-10, atol=1e-12)
        out[i] = sol.y[:3, -1]
    return out


def classify_orbit_region(a_au: float, q_au: float, r_helio_au: float = None) -> str:
    ref_a = a_au if (np.isfinite(a_au) and a_au > 0) else (r_helio_au or np.nan)
    if np.isfinite(q_au) and q_au < 1.3:
        return "NEA (Near-Earth)"
    if 1.3 <= ref_a < 4.5:
        return "Main-Belt Asteroid"
    if 4.5 <= ref_a < 5.6:
        return "Jupiter Trojan"
    if 5.6 <= ref_a < 30.0:
        return "Centaur"
    if np.isfinite(ref_a) and ref_a >= 30.0:
        return "TNO / Kuiper Belt"
    return "Unlinked"


def state_to_kepler(r, v):
    """แปลงเวกเตอร์สถานะ (r, v) เป็นองค์ประกอบวงโคจรเคปเลอร์ (a, e, i, q, r_helio)"""
    rmag = float(np.linalg.norm(r))
    vmag = float(np.linalg.norm(v))
    h = np.cross(r, v)
    hmag = float(np.linalg.norm(h))
    e_vec = np.cross(v, h) / MU_SUN - r / max(rmag, 1e-12)
    ecc = float(np.linalg.norm(e_vec))
    energy = 0.5 * vmag ** 2 - MU_SUN / max(rmag, 1e-12)
    a_au = -MU_SUN / (2.0 * energy) if abs(energy) > 1e-12 else np.inf
    eps = np.deg2rad(23.4392911)
    hz_ecl = h[2] * np.cos(eps) - h[1] * np.sin(eps)
    inc_deg = float(np.rad2deg(np.arccos(np.clip(hz_ecl / max(hmag, 1e-12), -1.0, 1.0))))
    q_au = a_au * (1.0 - ecc) if (np.isfinite(a_au) and a_au > 0) else rmag * max(0.0, 1.0 - ecc)
    oclass = classify_orbit_region(a_au, q_au, r_helio_au=rmag)

    return {
        "a_au": float(a_au),
        "e": float(ecc),
        "inc_deg": inc_deg,
        "q_au": float(q_au),
        "r_helio_au": rmag,
        "orbit_class": oclass,
    }


def estimate_distance_from_sky_rate(ra_deg: float, dec_deg: float, mjd: float, v_arcsec_hr: float) -> dict:
    """
    ประมาณระยะห่างจากดวงอาทิตย์ (r_helio_au) และคลาสวัตถุจากอัตราการเคลื่อนที่ปรากฏบนท้องฟ้า (arcsec/hr)
    โดยคำนวณความเร็วตั้งฉากของโลกจริง ณ เวลา MJD (ใช้ได้ทั้งกับข้อมูล V14 เดิมและตรวจทานความสมเหตุสมผลของวงโคจร)
    """
    omega_rad_day = max(float(v_arcsec_hr), 1e-4) * 24.0 / 206264.806247
    r_e, v_e = _earth_helio_posvel(float(mjd))
    u = _radec_to_unit(float(ra_deg), float(dec_deg))
    v_e_perp = float(np.linalg.norm(v_e - np.dot(v_e, u) * u))
    v_e_perp = max(v_e_perp, 0.005)

    # แก้สมการพารัลแลกซ์สะท้อน: omega * delta ≈ |v_e_perp - sqrt(MU_SUN / r_helio)|
    best_rho, best_err = 30.0, 1e9
    for rho in np.geomspace(0.15, 250.0, 400):
        r_vec = r_e + rho * u
        r_h = float(np.linalg.norm(r_vec))
        v_obj = np.sqrt(MU_SUN / max(r_h, 0.1))
        omega_model = abs(v_e_perp - 0.75 * v_obj) / rho
        err = abs(omega_model - omega_rad_day)
        if err < best_err:
            best_err = err
            best_rho = float(rho)

    r_helio = float(np.linalg.norm(r_e + best_rho * u))
    oclass = classify_orbit_region(r_helio, r_helio, r_helio_au=r_helio)
    return {
        "r_helio_au": round(r_helio, 2),
        "delta_au": round(best_rho, 2),
        "v_arcsec_hr": round(float(v_arcsec_hr), 4),
        "orbit_class": oclass,
    }


def fit_and_link_orbit(observations, rho_grid=DEFAULT_RHO_GRID):
    """
    เชื่อมจุดสังเกตการณ์หลายคืน observations = [(mjd, ra_deg, dec_deg), ...]
    เข้าสู่วงโคจรเคปเลอร์ 2-Body (รองรับทั้ง NEA/MBA 0.5-5.5 AU และ Centaur/TNO 10-100+ AU)
    ด้วย Väisälä Constant-Heliocentric-Radius Seed + Short-Arc Bound Prior + TRF (x_scale='jac')
    """
    obs = sorted([(float(o[0]), float(o[1]), float(o[2])) for o in observations], key=lambda x: x[0])
    if len(obs) < 3:
        raise ValueError("ต้องมีอย่างน้อย 3 จุดสังเกตการณ์เพื่อคำนวณวงโคจร")

    mjds = np.array([o[0] for o in obs], dtype=float)
    ras = np.array([o[1] for o in obs], dtype=float)
    decs = np.array([o[2] for o in obs], dtype=float)
    t0 = mjds[0]
    r_earth_all = _earth_helio_pos(mjds)
    r_e0 = r_earth_all[0]
    r_elast = r_earth_all[-1]

    u0 = _radec_to_unit(ras[0], decs[0])
    u_last = _radec_to_unit(ras[-1], decs[-1])
    dt_span = max(mjds[-1] - t0, 1e-3)
    n = len(obs)

    # Short-arc Väisälä regularization weight (fades to 0 as arc approaches 30 days)
    w_short = float(np.clip((30.0 - dt_span) / 30.0, 0.0, 1.0)) * 0.45

    def sky_residuals(x):
        r0, v0 = x[:3], x[3:]
        r_pred = _propagate_2body(r0, v0, t0, mjds)
        rho = r_pred - r_earth_all
        dist = np.maximum(np.linalg.norm(rho, axis=1), 1e-6)
        r_pred = _propagate_2body(r0, v0, t0, mjds - dist / C_AU_DAY)
        rho = r_pred - r_earth_all
        dist = np.maximum(np.linalg.norm(rho, axis=1), 1e-6)

        ra_pred = np.rad2deg(np.arctan2(rho[:, 1], rho[:, 0])) % 360.0
        dec_pred = np.rad2deg(np.arcsin(np.clip(rho[:, 2] / dist, -1.0, 1.0)))

        dra = ((ra_pred - ras + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(decs)) * 3600.0
        ddec = (dec_pred - decs) * 3600.0
        return np.concatenate([dra, ddec])

    def opt_residuals(x):
        sky_res = sky_residuals(x)
        if w_short <= 0.0:
            return sky_res
        r0, v0 = x[:3], x[3:]
        rmag = max(float(np.linalg.norm(r0)), 0.1)
        v_circ = np.sqrt(MU_SUN / rmag)
        # Scale prior stronger for outer Solar System short arcs where 4-day sky curvature is tiny
        dist_boost = 1.0 + np.clip((rmag - 5.0) / 15.0, 0.0, 3.0)
        w_eff = w_short * dist_boost
        rad_vel_term = w_eff * (float(np.dot(r0, v0)) / (rmag * v_circ))
        speed_term = w_eff * ((float(np.linalg.norm(v0)) - v_circ) / v_circ)
        return np.concatenate([sky_res, [rad_vel_term, speed_term]])

    best = None
    for rho_try in rho_grid:
        r_guess_0 = r_e0 + rho_try * u0
        R0_sq = float(np.dot(r_guess_0, r_guess_0))
        # Solve |r_elast + rho_last * u_last|^2 = R0_sq so initial seed keeps constant heliocentric radius (Väisälä seed!)
        b_q = float(np.dot(r_elast, u_last))
        disc = b_q * b_q - (float(np.dot(r_elast, r_elast)) - R0_sq)
        rho_last = (-b_q + np.sqrt(disc)) if (disc >= 0.0 and (-b_q + np.sqrt(disc)) > 0.05) else rho_try

        r_guess_last = r_elast + rho_last * u_last
        r_mid = 0.5 * (r_guess_0 + r_guess_last)
        rmid_mag = max(float(np.linalg.norm(r_mid)), 0.2)
        v_guess_0 = (r_guess_last - r_guess_0) / dt_span + 0.5 * (MU_SUN * r_mid / (rmid_mag ** 3)) * dt_span
        x_init = np.concatenate([r_guess_0, v_guess_0])
        try:
            res = least_squares(opt_residuals, x_init, method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, max_nfev=250)
            r_fit, v_fit = res.x[:3], res.x[3:]
            res_arcsec = sky_residuals(res.x)
            sep_arcsec = np.hypot(res_arcsec[:n], res_arcsec[n:])
            rms_arcsec = float(np.sqrt(np.mean(sep_arcsec ** 2)))
            elements = state_to_kepler(r_fit, v_fit)
            e_val = elements["e"]
            q_val = elements["q_au"]
            # Prefer physically bound Solar System orbits with low sky RMS
            penalty = 0.0 if (e_val < 0.98 and q_val > 0.05) else (1000.0 + 500.0 * max(0.0, e_val - 0.98))
            if e_val > 0.65 and dt_span < 15.0:
                penalty += 2.5 * (e_val - 0.65)
            score = rms_arcsec + penalty
            if best is None or score < best[0]:
                delta0 = float(np.linalg.norm(r_fit - r_e0))
                best = (score, {
                    "t0_mjd": float(t0),
                    "r0_au": r_fit,
                    "v0_au_day": v_fit,
                    "r_helio_au": elements["r_helio_au"],
                    "delta_au": delta0,
                    "rms_arcsec": rms_arcsec,
                    "is_valid_link": bool(
                        rms_arcsec < 2.5
                        and elements["e"] < 1.02
                        and elements["a_au"] > 0.3
                        and elements["q_au"] > 0.05
                    ),
                    "elements": elements,
                })
        except Exception:
            continue

    if best is None:
        return {
            "t0_mjd": float(t0),
            "r0_au": np.zeros(3),
            "v0_au_day": np.zeros(3),
            "r_helio_au": np.nan,
            "delta_au": np.nan,
            "rms_arcsec": 9999.0,
            "is_valid_link": False,
            "elements": {
                "a_au": np.nan,
                "e": np.nan,
                "inc_deg": np.nan,
                "q_au": np.nan,
                "r_helio_au": np.nan,
                "orbit_class": "Unlinked",
            },
        }
    return best[1]


def predict_ephemeris(fit_result, target_mjds):
    """คำนวณพิกัด (RA, Dec) สำหรับอนาคต (Recovery) หรืออดีต (Precovery)"""
    mjds = np.atleast_1d(np.asarray(target_mjds, dtype=float))
    r0, v0, t0 = fit_result["r0_au"], fit_result["v0_au_day"], fit_result["t0_mjd"]
    r_earth = _earth_helio_pos(mjds)
    r_obj = _propagate_2body(r0, v0, t0, mjds)
    dist = np.linalg.norm(r_obj - r_earth, axis=1)
    r_obj = _propagate_2body(r0, v0, t0, mjds - dist / C_AU_DAY)
    rho = r_obj - r_earth
    delta = np.linalg.norm(rho, axis=1)
    r_helio = np.linalg.norm(r_obj, axis=1)
    ra = np.rad2deg(np.arctan2(rho[:, 1], rho[:, 0])) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(rho[:, 2] / delta, -1.0, 1.0)))
    return [
        {
            "mjd": float(mjds[i]),
            "iso_utc": Time(mjds[i], format="mjd").iso[:16],
            "ra_deg": float(ra[i]),
            "dec_deg": float(dec[i]),
            "delta_au": float(delta[i]),
            "r_helio_au": float(r_helio[i]),
        }
        for i in range(len(mjds))
    ]


def _skybot_check_fast(ra_deg: float, dec_deg: float, mjd: float, radius_arcsec: float = 30.0):
    """ตรวจ SkyBoT แบบเร็ว (HTTP ตรง) คืน (status, name): ('KNOWN', name) | ('NONE', None) | ('TIMEOUT_OR_ERR', None)"""
    import requests
    params = {
        "-ep": f"{float(mjd) + 2400000.5:.6f}",
        "-ra": f"{float(ra_deg):.6f}",
        "-dec": f"{float(dec_deg):.6f}",
        "-rs": f"{radius_arcsec:.1f}",
        "-mime": "text",
        "-output": "object",
    }
    for _attempt in range(2):
        try:
            r = requests.get(
                "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
                params=params,
                timeout=20,
            )
            if r.status_code != 200:
                continue
            if "No solar system object" in r.text:
                return "NONE", None
            for ln in r.text.splitlines():
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                cols = [c.strip() for c in ln.split("|")]
                if len(cols) >= 8:
                    try:
                        if float(cols[7]) <= radius_arcsec:
                            name = f"{cols[0]} {cols[1]}".strip() if cols[0] != "-" else cols[1]
                            return "KNOWN", name
                    except Exception:
                        continue
            return "NONE", None
        except Exception:
            continue
    return "TIMEOUT_OR_ERR", None


def scan_ztf_moving_candidates(max_objects: int = 12, max_fields: int = 3, include_known: bool = False):
    """
    ZTF ndet=1..2 Tracklet Linker + 2-Body Orbit Linker:
    ดาวเคราะห์น้อยจริงเคลื่อนที่เร็ว (~10-80"/ชม.) ทำให้ ZTF สร้าง oid ใหม่ทุกเฟรม (ndet=1)
    ฟังก์ชันนี้จะ:
      1) หาฟิลด์ล่าสุดที่มี ZTF asteroid (ndet=1..2) สูงสุด max_fields ฟิลด์ (ห่างกัน > 2°)
      2) ดึงจุด asteroid (ndet=1..2) ในรัศมี 1.5° ย้อนหลัง 5 วัน
      3) เชื่อมจุดคนละ oid >= 3 เวลา ที่วิ่งเป็นเส้นตรงด้วยความเร็ว 0.5-120"/ชม. (RMS <= 2.5")
      4) ตรวจ SkyBoT (ตัดตัวรู้จักออก เว้นแต่ include_known=True)
      5) ฟิตวงโคจรเคปเลอร์ 2-Body + ทำนายพิกัดวันนี้/พรุ่งนี้/+3 วัน
    """
    import math
    import requests

    url = "https://api.alerce.online/ztf/v1/objects/"
    try:
        r0 = requests.get(
            url,
            params={
                "classifier": "stamp_classifier",
                "class_name": "asteroid",
                "probability": 0.6,
                "ndet": [1, 2],
                "page_size": 40,
                "order_by": "lastmjd",
                "order_mode": "DESC",
            },
            timeout=20,
        )
        if r0.status_code != 200:
            return []
        seeds = r0.json().get("items", [])
    except Exception:
        return []

    if not seeds:
        return []

    # เลือกจุดศูนย์กลางฟิลด์ที่แตกต่างกัน (ห่างกันอย่างน้อย 2.0 องศา)
    field_centers = []
    for s in seeds:
        sra, sdec, smjd = s.get("meanra"), s.get("meandec"), s.get("lastmjd")
        if sra is None or sdec is None or smjd is None:
            continue
        sra, sdec, smjd = float(sra), float(sdec), float(smjd)
        if all(
            math.hypot((sra - fc[0]) * math.cos(math.radians(fc[1])), sdec - fc[1]) > 2.0
            for fc in field_centers
        ):
            field_centers.append((sra, sdec, smjd))
        if len(field_centers) >= max_fields:
            break

    now_mjd = Time.now().mjd
    discoveries = []
    seen_tracklet_keys = set()

    for ra_c, dec_c, mjd_max in field_centers:
        pts = []
        for page in (1, 2, 3):
            try:
                r = requests.get(
                    url,
                    params={
                        "classifier": "stamp_classifier",
                        "class_name": "asteroid",
                        "probability": 0.5,
                        "ndet": [1, 2],
                        "ra": ra_c,
                        "dec": dec_c,
                        "radius": 5400,  # 1.5 deg cone
                        "firstmjd": [mjd_max - 5.0, mjd_max + 0.1],
                        "page": page,
                        "page_size": 100,
                        "order_by": "lastmjd",
                        "order_mode": "DESC",
                    },
                    timeout=20,
                )
                if r.status_code != 200:
                    break
                items = r.json().get("items", [])
                pts.extend(items)
                if len(items) < 100:
                    break
            except Exception:
                break

        arr = [
            (float(p["lastmjd"]), float(p["meanra"]), float(p["meandec"]), str(p["oid"]))
            for p in pts
            if p.get("lastmjd") and p.get("meanra") is not None and p.get("meandec") is not None and p.get("oid")
        ]
        arr.sort(key=lambda z: z[0])
        if len(arr) < 3:
            continue

        cosd = math.cos(math.radians(dec_c))
        t = np.array([z[0] for z in arr], dtype=float)
        x = np.array([(z[1] - ra_c) * cosd * 3600.0 for z in arr], dtype=float)
        y = np.array([(z[2] - dec_c) * 3600.0 for z in arr], dtype=float)

        n = len(arr)
        used = set()
        for i in range(n):
            if i in used or len(discoveries) >= max_objects:
                continue
            for j in range(i + 1, n):
                if j in used:
                    continue
                dt = t[j] - t[i]
                if dt < 0.005 or dt > 2.5:
                    continue
                vx = (x[j] - x[i]) / dt  # arcsec/day
                vy = (y[j] - y[i]) / dt
                speed_hr = math.hypot(vx, vy) / 24.0
                if not (0.5 <= speed_hr <= 120.0):
                    continue

                chain = [i, j]
                for k in range(j + 1, n):
                    if k in used:
                        continue
                    dtk = t[k] - t[i]
                    if (t[k] - t[chain[-1]]) < 0.005 or dtk > 4.5:
                        continue
                    px = x[i] + vx * dtk
                    py = y[i] + vy * dtk
                    tol = 3.0 if dtk < 0.3 else 12.0
                    if math.hypot(x[k] - px, y[k] - py) <= tol:
                        chain.append(k)

                if len(chain) < 3:
                    continue

                tc = t[chain] - t[chain[0]]
                xc, yc = x[chain], y[chain]
                px_fit = np.polyval(np.polyfit(tc, xc, 1), tc)
                py_fit = np.polyval(np.polyfit(tc, yc, 1), tc)
                lin_rms = float(np.sqrt(np.mean((xc - px_fit) ** 2 + (yc - py_fit) ** 2)))
                shift_arcsec = float(math.hypot(xc[-1] - xc[0], yc[-1] - yc[0]))
                span_d = float(tc[-1])
                if lin_rms > 2.5 or shift_arcsec < 3.0:
                    continue

                obs = [(arr[k][0], arr[k][1], arr[k][2]) for k in chain]
                oids = [arr[k][3] for k in chain]
                tkey = tuple(oids[:2])
                if tkey in seen_tracklet_keys:
                    used.update(chain)
                    break
                seen_tracklet_keys.add(tkey)
                used.update(chain)

                # ตรวจ SkyBoT ที่จุดล่าสุดของ tracklet (แยก TIMEOUT ออกจาก NONE เพื่อไม่ให้แจ้งเตือนหลอกตอน SkyBoT ล่ม)
                sb_status, known_name = _skybot_check_fast(obs[-1][1], obs[-1][2], obs[-1][0], radius_arcsec=30.0)
                if sb_status == "KNOWN" and not include_known:
                    print(f"  [Tracklet Known] {oids[0]}.. ({len(obs)} pts, {speed_hr:.1f}\"/hr) -> SkyBoT: {known_name}")
                    break
                if sb_status == "TIMEOUT_OR_ERR" and not include_known:
                    print(f"  [Tracklet SkyBoT Timeout] {oids[0]}.. ({len(obs)} pts, {speed_hr:.1f}\"/hr) -> skip alert (unverified)")
                    break

                try:
                    fit = fit_and_link_orbit(obs)
                    if not fit.get("is_valid_link"):
                        break
                    pred_now = predict_ephemeris(fit, [now_mjd, now_mjd + 1.0, now_mjd + 3.0])
                    discoveries.append({
                        "oid": oids[0],
                        "linked_oids": oids,
                        "known_skybot": known_name if sb_status == "KNOWN" else sb_status,
                        "n_obs": len(obs),
                        "span_days": span_d,
                        "shift_arcsec": shift_arcsec,
                        "speed_arcsec_hr": round(speed_hr, 2),
                        "rms_arcsec": fit["rms_arcsec"],
                        "elements": fit["elements"],
                        "ephemeris": pred_now,
                    })
                except Exception:
                    pass
                break

    return discoveries

