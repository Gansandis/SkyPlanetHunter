"""
tno_velocity_prior.py  (V15)

สร้างกริดความเร็ว (px/ชม.) สำหรับ shift-and-stack จาก "เรขาคณิตจริง" ของระบบสุริยะ
แทนกริดกว้างๆ 0.08-1.5 px/ชม. ของ V14 (ซึ่งช้าเกินกว่า TNO จริง ~7-12 px/ชม. ที่ 40 AU)

หลักการ: สำหรับระยะห่างจากโลก delta (15-400 AU) ตามแนวสายตาของฟิลด์ ณ เวลา MJD
  v_obj  = v_circ(r) * (s_t*T + s_r*R + s_n*N)   (วงกลม ± ความเยื้องศูนย์/ความเอียงพอประมาณ)
  pm     = (v_obj - v_earth)_perp / delta         (rad/day)
แล้วแปลงเป็น px/ชม. ผ่าน WCS ของ cutout จากนั้น quantize เป็นเซลล์ dv = smear_px / span_hr
ตัดเซลล์ที่ระยะเคลื่อนรวมตลอดช่วงเวลา > max_disp_px ออก (วัตถุจะหลุด cutout)
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from orbit_linker import MU_SUN, _earth_helio_posvel, _radec_to_unit

EPS_ECL = math.radians(23.4392911)
N_ECL = np.array([0.0, -math.sin(EPS_ECL), math.cos(EPS_ECL)])  # ขั้วเหนือ ecliptic ใน ICRS


def _sky_basis(ra_deg: float, dec_deg: float):
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    e_ra = np.array([-math.sin(a), math.cos(a), 0.0])
    e_dec = np.array([-math.sin(d) * math.cos(a), -math.sin(d) * math.sin(a), math.cos(d)])
    return e_ra, e_dec


def _pm_to_pixel_rates(pm_ra_cosdec, pm_dec, ra_deg, dec_deg, wcs=None, pix_scale=0.263):
    """pm เป็น rad/day (เรียงตามแกน RA*cos(dec), Dec) -> (vx, vy) px/ชม."""
    pm_ra_cosdec = np.asarray(pm_ra_cosdec, dtype=float)
    pm_dec = np.asarray(pm_dec, dtype=float)
    if wcs is None:
        scale_rad = math.radians(pix_scale / 3600.0)
        vx = -pm_ra_cosdec / scale_rad / 24.0   # ตะวันออกอยู่ซ้าย (north-up)
        vy = pm_dec / scale_rad / 24.0
        return vx, vy
    # ใช้ WCS: ย้ายตำแหน่งกลางภาพไป 1 วัน แล้ววัด Δpixel
    shp = getattr(wcs, "array_shape", None) or (1536, 1536)
    cx, cy = (shp[1] - 1) / 2.0, (shp[0] - 1) / 2.0
    c = wcs.pixel_to_world(cx, cy)
    ra0, dec0 = float(c.ra.deg), float(c.dec.deg)
    cosd = math.cos(math.radians(dec0))
    dra = np.rad2deg(pm_ra_cosdec) / max(cosd, 1e-6)
    ddec = np.rad2deg(pm_dec)
    px, py = wcs.all_world2pix(ra0 + dra, dec0 + ddec, 0)
    return (np.asarray(px) - cx) / 24.0, (np.asarray(py) - cy) / 24.0


def prior_velocity_grid(
    ra_deg: float,
    dec_deg: float,
    mjd: float,
    span_days: float,
    wcs=None,
    pix_scale: float = 0.263,
    d_min_au: float = 15.0,
    d_max_au: float = 400.0,
    n_dist: int = 140,
    smear_px: float = 2.5,
    max_disp_px: float = 1000.0,
    max_vels: int = 6000,
) -> Tuple[List[Tuple[float, float]], dict]:
    """
    คืน (vel_grid, info). vel_grid = [(vx, vy)] px/ชม. ว่างได้ถ้าวัตถุทุกระยะเคลื่อนเกิน cutout
    info = {n_raw, n_cells, dv, span_hr, d_range_au, v_range, tag}
    """
    span_hr = max(float(span_days) * 24.0, 1.0)
    r_e, v_e = _earth_helio_posvel(float(mjd))
    u = _radec_to_unit(float(ra_deg), float(dec_deg))
    e_ra, e_dec = _sky_basis(ra_deg, dec_deg)

    # ช่วงพารามิเตอร์วงโคจร (เทียบกับวงกลม): สัมผัส 0.85-1.05, รัศมี ±0.20, เอียง ±0.20
    rng_t, rng_r, rng_n = (0.85, 1.05), (-0.20, 0.20), (-0.20, 0.20)

    # แมทริกซ์ pm(rad/day) -> px/hr (เชิงเส้น) จาก WCS
    ex, ey = _pm_to_pixel_rates([1e-4, 0.0], [0.0, 1e-4], ra_deg, dec_deg, wcs=wcs, pix_scale=pix_scale)
    M = np.array([[ex[0], ex[1]], [ey[0], ey[1]]]) / 1e-4  # คอลัมน์ = (pm_ra*cosd, pm_dec)

    def to_px(v_vec_au_day, delta):
        vp = v_vec_au_day - np.dot(v_vec_au_day, u) * u
        pm = np.array([np.dot(vp, e_ra), np.dot(vp, e_dec)]) / delta
        return M @ pm

    # เตรียมเรขาคณิตต่อระยะ: base (วัตถุนิ่งในกรอบสัมพัทธ์) + แกน A_t,A_r,A_n (px/hr ต่อหน่วย s)
    geo = []
    for delta in np.geomspace(d_min_au, d_max_au, n_dist):
        r_vec = r_e + delta * u
        r_h = float(np.linalg.norm(r_vec))
        if r_h < 5.0:
            continue
        r_hat = r_vec / r_h
        t_hat = np.cross(N_ECL, r_hat)
        t_hat /= max(np.linalg.norm(t_hat), 1e-9)
        v_c = math.sqrt(MU_SUN / r_h)
        base = to_px(-v_e, delta)
        geo.append((delta, base, to_px(v_c * t_hat, delta), to_px(v_c * r_hat, delta), to_px(v_c * N_ECL, delta)))
    if not geo:
        return [], {"n_raw": 0, "n_cells": 0, "tag": "NO_GEOMETRY"}

    def fill(dv):
        """เติมพื้นที่ parallelogram ของ (s_t,s_r,s_n) ให้หนาแน่นพอ (ระยะห่างตัวอย่าง ≤ 0.5·dv) แล้ว quantize เป็นเซลล์"""
        out_v, out_d = [], []
        for delta, base, At, Ar, An in geo:
            nt = int(math.ceil((rng_t[1] - rng_t[0]) * np.linalg.norm(At) / (0.5 * dv))) + 1
            nr = int(math.ceil((rng_r[1] - rng_r[0]) * np.linalg.norm(Ar) / (0.5 * dv))) + 1
            nn = int(math.ceil((rng_n[1] - rng_n[0]) * np.linalg.norm(An) / (0.5 * dv))) + 1
            T, R, N = np.meshgrid(np.linspace(*rng_t, min(nt, 40)), np.linspace(*rng_r, min(nr, 40)),
                                  np.linspace(*rng_n, min(nn, 40)), indexing="ij")
            vv = base[None, :] + T.reshape(-1, 1) * At + R.reshape(-1, 1) * Ar + N.reshape(-1, 1) * An
            out_v.append(vv)
            out_d.append(np.full(len(vv), delta))
        vv = np.concatenate(out_v)
        dd = np.concatenate(out_d)
        return vv, dd

    dv = smear_px / span_hr
    while True:
        vv, dd = fill(dv)
        sp_all = np.hypot(vv[:, 0], vv[:, 1])
        keep = sp_all * span_hr <= max_disp_px
        if not np.any(keep):
            return [], {"n_raw": int(len(vv)), "n_cells": 0, "span_hr": span_hr, "tag": "SPAN_TOO_LONG_FOR_CUTOUT",
                        "v_min_px_hr": float(sp_all.min()), "d_range_au": (d_min_au, d_max_au)}
        vk, dk = vv[keep], dd[keep]
        cells = np.unique(np.round(vk / dv).astype(np.int64), axis=0)
        if len(cells) <= max_vels or dv > 0.5:
            break
        dv *= 1.15
    grid = [(float(cx * dv), float(cy * dv)) for cx, cy in cells]
    sp = np.hypot(vk[:, 0], vk[:, 1])
    info = {
        "n_raw": int(len(vv)), "n_cells": len(grid), "dv": float(dv), "span_hr": span_hr,
        "smear_px": float(dv * span_hr),
        "d_range_au": (float(dk.min()), float(dk.max())),
        "v_range_px_hr": (float(sp.min()), float(sp.max())),
        "tag": "OK",
    }
    return grid, info


def velocity_to_distance_au(vx_px_hr: float, vy_px_hr: float, ra_deg: float, dec_deg: float, mjd: float,
                            wcs=None, pix_scale: float = 0.263) -> Optional[float]:
    """ประมาณระยะจากโลก (AU) ของเวกเตอร์ความเร็วที่ตรวจพบ โดยหาเซลล์ prior ที่ใกล้ที่สุด (วงกลมล้วน s=(1,0,0))"""
    r_e, v_e = _earth_helio_posvel(float(mjd))
    u = _radec_to_unit(float(ra_deg), float(dec_deg))
    e_ra, e_dec = _sky_basis(ra_deg, dec_deg)
    best, best_err = None, 1e18
    for delta in np.geomspace(5.0, 600.0, 300):
        r_vec = r_e + delta * u
        r_h = float(np.linalg.norm(r_vec))
        if r_h < 1.0:
            continue
        r_hat = r_vec / r_h
        t_hat = np.cross(N_ECL, r_hat)
        t_hat /= max(np.linalg.norm(t_hat), 1e-9)
        v_rel = math.sqrt(MU_SUN / r_h) * t_hat - v_e
        v_perp = v_rel - np.dot(v_rel, u) * u
        vx, vy = _pm_to_pixel_rates([np.dot(v_perp, e_ra) / delta], [np.dot(v_perp, e_dec) / delta],
                                    ra_deg, dec_deg, wcs=wcs, pix_scale=pix_scale)
        err = math.hypot(float(vx[0]) - vx_px_hr, float(vy[0]) - vy_px_hr)
        if err < best_err:
            best, best_err = float(delta), err
    return best


if __name__ == "__main__":
    # ตัวอย่าง: field DES-SN X2 (RA 35.3, Dec -6.4) MJD 56540
    for span in (1.0, 2.0, 4.0, 8.0):
        g, info = prior_velocity_grid(35.27, -6.37, 56540.0, span)
        print(f"span={span:>4} d -> {info}")
