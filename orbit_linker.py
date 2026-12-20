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


def scan_ztf_moving_candidates(max_objects: int = 12):
    """ดึงวัตถุเคลื่อนที่หลายคืน (ndet >= 3) จาก ALeRCE ZTF -> ตัดวัตถุรู้จักใน SkyBoT -> เชื่อมวงโคจร + ทำนายพิกัดวันนี้"""
    import requests
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astroquery.imcce import Skybot

    url = "https://api.alerce.online/ztf/v1/objects/"
    params = {
        "classifier": "stamp_classifier",
        "class_name": "asteroid",
        "probability": 0.6,
        "ndet": 3,
        "page_size": max_objects,
        "order_by": "lastmjd",
        "order_mode": "DESC",
    }
    try:
        r = requests.get(url, params=params, timeout=20)
        if r.status_code != 200:
            return []
        items = r.json().get("items", [])
    except Exception:
        return []

    now_mjd = Time.now().mjd
    discoveries = []
    for it in items:
        oid = it.get("oid")
        if not oid:
            continue
        try:
            dr = requests.get(f"https://api.alerce.online/ztf/v1/objects/{oid}/detections", timeout=15)
            if dr.status_code != 200:
                continue
            dets = dr.json()
            obs = []
            for d in dets:
                if d.get("mjd") and d.get("ra") is not None and d.get("dec") is not None:
                    if float(d.get("rb") or 0.0) >= 0.4:
                        obs.append((float(d["mjd"]), float(d["ra"]), float(d["dec"])))
            if len(obs) < 3:
                continue
            obs.sort(key=lambda x: x[0])
            span_d = obs[-1][0] - obs[0][0]
            if span_d < 0.02:
                continue
            c0 = SkyCoord(obs[0][1] * u.deg, obs[0][2] * u.deg)
            c1 = SkyCoord(obs[-1][1] * u.deg, obs[-1][2] * u.deg)
            shift_arcsec = float(c0.separation(c1).arcsec)
            if shift_arcsec < 1.5:
                continue

            known = False
            try:
                sb = Skybot.cone_search(c1, 20 * u.arcsec, Time(obs[-1][0], format="mjd"))
                if sb is not None and len(sb) > 0:
                    known = True
            except Exception:
                known = False
            if known:
                continue

            fit = fit_and_link_orbit(obs)
            if not fit["is_valid_link"]:
                continue

            pred_now = predict_ephemeris(fit, [now_mjd, now_mjd + 1.0, now_mjd + 3.0])
            discoveries.append({
                "oid": oid,
                "n_obs": len(obs),
                "span_days": span_d,
                "shift_arcsec": shift_arcsec,
                "rms_arcsec": fit["rms_arcsec"],
                "elements": fit["elements"],
                "ephemeris": pred_now,
            })
        except Exception:
            continue
    return discoveries
