try:
    from tess_anomaly_vetter import detect_optical_anomalies
except Exception:
    detect_optical_anomalies = None

import os
import sys
import io
import json
import socket
import requests
import numpy as np
import matplotlib.pyplot as plt
import lightkurve as lk
from PIL import Image as PILImage
from datetime import datetime, timezone
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.mast import Catalogs, Observations, conf as mast_conf

# ป้องกัน MAST/lightkurve ค้างนาน 600 วิ (ค่าเริ่มต้นของ astroquery) จนชนเพดาน 17 นาทีของ GitHub Actions
socket.setdefaulttimeout(45)
try:
    mast_conf.timeout = 45
    Catalogs.TIMEOUT = 45
    Observations.TIMEOUT = 45
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from watchdog_hunt import fetch_latest_ztf_alerts, check_transit_flatness
from identifier import identify_sky_object
from discovery_engine import (
    get_star_profile,
    query_nasa_known_planets,
    check_nasa_archive,
    classify_planet_type,
    estimate_teq_hz,
)
from exoplanet_hunter import ExoplanetHunter
from notifier import send_alert

STATE_PATH = os.path.join(BASE_DIR, "sweep_state.json")


def build_sky_grid():
    grid = []
    for dec in [-66.5, -64.5, -68.5, 66.5, 64.5, 0.0, -20.0, 20.0, -40.0, 40.0]:
        for ra in range(0, 360, 4):
            grid.append((float(ra), float(dec)))
    return grid


def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
    else:
        st = {}
    st.setdefault("grid_index", 0)
    st.setdefault("total_scanned", 0)
    st.setdefault("total_alerts", 0)
    st.setdefault("scanned_tics", [])
    st.setdefault("seen_ztf_oids", [])
    st.setdefault("sent_alert_keys", [])
    st.setdefault("recent_anom_btjds", [])
    st.setdefault("last_heartbeat_date", "")
    st.setdefault("last_run_utc", None)
    return st


def save_state(state):
    state["scanned_tics"] = state["scanned_tics"][-50000:]
    state["seen_ztf_oids"] = state["seen_ztf_oids"][-5000:]
    state["sent_alert_keys"] = state.get("sent_alert_keys", [])[-10000:]
    state["recent_anom_btjds"] = state.get("recent_anom_btjds", [])[-200:]
    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def confirm_multi_sector(star_name: str, p: float, t0, dur_d: float):
    """ด่านที่ 2: โหลดข้อมูล TESS สูงสุด 3 Sectors มาต่อกราฟกันเพื่อยืนยันสัญญาณซ้ำ"""
    try:
        sr = lk.search_lightcurve(star_name, mission="TESS", author="SPOC")
        if sr is None or len(sr) < 2:
            return True, None, None, 1  # มีแค่ 1 sector ให้ใช้ผลจากรอบแรก
        lcc = sr[:3].download_all()
        if lcc is None or len(lcc) == 0:
            return True, None, None, 1
        lc_multi = lcc.stitch().remove_nans().flatten(window_length=401)
        is_clean, snr_m, folded_m = check_transit_flatness(lc_multi, p, t0, dur_d)
        return is_clean, snr_m, folded_m, len(lcc)
    except Exception:
        return True, None, None, 1


def download_legacy_cutout(ra: float, dec: float, out_path: str):
    """ดึงภาพสีอ้างอิงลึก DESI Legacy Survey DR10 พร้อมวงกลมชี้พิกัด (ถ้าภาพดำ/นอกพื้นที่ สลับไป DSS2 Color)"""
    arr = None
    src_label = "Legacy Survey DR10"
    try:
        url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra}&dec={dec}&size=120&layer=ls-dr10&pixscale=0.262"
        r = requests.get(url, timeout=15)
        if r.ok and len(r.content) > 1500:
            cand = np.array(PILImage.open(io.BytesIO(r.content)))
            if cand.ndim == 3 and cand.std() > 3.0:
                arr = cand
    except Exception:
        pass
    if arr is None:
        try:
            dss_url = (
                f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
                f"?hips=CDS/P/DSS2/color&width=120&height=120&fov=0.03&projection=TAN"
                f"&coordsys=icrs&ra={ra:.5f}&dec={dec:.5f}&format=jpg"
            )
            r2 = requests.get(dss_url, timeout=20)
            if r2.ok and len(r2.content) > 1500:
                cand2 = np.array(PILImage.open(io.BytesIO(r2.content)))
                if cand2.ndim == 3 and cand2.std() > 3.0:
                    arr = cand2
                    src_label = "DSS2 Color (All-Sky)"
        except Exception:
            pass
    if arr is None:
        return None
    try:
        fig, ax = plt.subplots(figsize=(4.5, 4.5), facecolor="#060913")
        ax.imshow(arr)
        ax.scatter([arr.shape[1] / 2.0], [arr.shape[0] / 2.0], s=220, facecolors="none", edgecolors="#38bdf8", linewidths=1.8)
        ax.set_title(f"{src_label} | RA={ra:.4f}, Dec={dec:.4f}", color="#f8fafc", fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()
        plt.savefig(out_path, dpi=130, facecolor="#060913", bbox_inches="tight")
        plt.close(fig)
        return out_path
    except Exception:
        return None


def run_archive_sweep(batch_stars: int = 15, ztf_limit: int = 5):
    state = load_state()
    grid = build_sky_grid()
    scanned_set = set(state["scanned_tics"])
    seen_ztf = set(state["seen_ztf_oids"])
    sent_alerts = set(state["sent_alert_keys"])

    alerts_dir = os.path.join(BASE_DIR, "alerts")
    os.makedirs(alerts_dir, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    ts = now_utc.strftime("%Y%m%d_%H%M")
    today_str = now_utc.strftime("%Y-%m-%d")

    found_alerts = []
    report_lines = [
        f"# 🌌 Sky Planet Hunter — Archive Sweep Report ({ts} UTC)",
        f"- **ความคืบหน้าสะสม:** สแกนไปแล้ว `{state['total_scanned']}` ดวง | กริดช่องที่ `{state['grid_index']}/{len(grid)}`",
        "",
    ]

    # --- 1) ตรวจ ZTF Nightly Stream (กันซ้ำ + แนบภาพ Legacy Survey + ส่ง Telegram) ---
    ztf_items = fetch_latest_ztf_alerts(limit=ztf_limit)
    for obj in ztf_items:
        oid = obj.get("oid", "")
        ra, dec, lastmjd = obj.get("meanra"), obj.get("meandec"), obj.get("lastmjd")
        ndet_val = obj.get("ndet")
        ztf_key = f"ztf:{oid}"
        if not oid or oid in seen_ztf or ztf_key in sent_alerts or ra is None or dec is None:
            continue
        seen_ztf.add(oid)
        state["seen_ztf_oids"].append(oid)

        ident = identify_sky_object(float(ra), float(dec), mjd=float(lastmjd) if lastmjd else None, radius_arcsec=10.0)
        if not ident["solar_system"] and not ident["ned"] and not ident["stars"]:
            t_str = Time(float(lastmjd), format="mjd").iso[:16] if lastmjd else "N/A"
            img_name = f"ztf_{oid}_{ts}.png"
            img_path = download_legacy_cutout(float(ra), float(dec), os.path.join(alerts_dir, img_name))
            raw_img = "https://raw.githubusercontent.com/Gansandis/SkyPlanetHunter/main/alerts/" + img_name
            alerce_url = "https://alerce.online/object/" + oid
            msg_lines = [
                f"- **🚨 [ZTF UNCATALOGUED] `{oid}`** (`{t_str} UTC`)",
                f"  ↳ พิกัด `RA={ra:.4f}, Dec={dec:.4f}` | {ident['summary']}",
                f"  ↳ ดูภาพสด ZTF: {alerce_url}",
            ]
            tg_lines = [
                f"🚨 [ZTF UNCATALOGUED] {oid} ({t_str} UTC)",
                f"• พิกัด RA={ra:.4f}, Dec={dec:.4f} | {ident['summary']}",
                f"• ดูภาพสด ZTF: {alerce_url}",
            ]
            state["total_alerts"] += 1
            ndet_badge = ""
            try:
                import requests as _rq
                _dets = _rq.get(f'https://api.alerce.online/ztf/v1/objects/{oid}/detections', timeout=10)
                _prbs = _rq.get(f'https://api.alerce.online/ztf/v1/objects/{oid}/probabilities', timeout=10)
                _parts = []
                _last = None
                _ai_is_bogus = False
                _ai_part = None
                if _prbs.ok and _prbs.json():
                    _top = max(_prbs.json(), key=lambda x: x.get('probability', 0))
                    _cls = str(_top.get('class_name') or '')
                    _prob = float(_top.get('probability', 0.0))
                    if _cls.lower() == 'bogus' and _prob >= 0.5:
                        _ai_is_bogus = True
                    _ai_part = f"AI={_cls} ({_prob*100:.1f}%)"
                if _dets.ok and _dets.json():
                    _dets_list = _dets.json()
                    if ndet_val is None:
                        ndet_val = len(_dets_list)
                    _last = max(_dets_list, key=lambda x: x.get('mjd', 0))
                    _rb = _last.get('rb')
                    _drb = _last.get('drb')
                    _tag = ''
                    if _drb is not None:
                        if _ai_is_bogus:
                            _tag = ' ⚠️ [DRB/AI Conflict: Bogus?]'
                        elif _drb >= 0.9:
                            _tag = ' ✅ [High-Conf Real]'
                        elif _drb < 0.2:
                            _tag = ' ⚠️ [Likely Bogus?]'
                    if _rb is not None:
                        _parts.append(f'rb={_rb:.2f} | drb={_drb:.4f}{_tag}' if _drb is not None else f'rb={_rb:.2f}')
                if ndet_val is not None:
                    _nd = int(ndet_val)
                    if _nd <= 5:
                        ndet_badge = f"🆕 [NEW Transient | ndet={_nd}]"
                    elif _nd <= 20:
                        ndet_badge = f"🔎 [Recent | ndet={_nd}]"
                    else:
                        ndet_badge = f"♻️ [Known Variable/AGN | ndet={_nd}]"
                    _parts.insert(0, ndet_badge)
                if _ai_part:
                    _parts.append(_ai_part)
                if _parts:
                    # Auto-Tag: SkyBoT (Asteroid) & WISeREP (SN/TNS) [non-destructive]
                    _ra_v = _last.get('ra') if isinstance(_last, dict) else None
                    _dec_v = _last.get('dec') if isinstance(_last, dict) else None
                    _mjd_v = _last.get('mjd') if isinstance(_last, dict) else None
                    if _ra_v is not None and _dec_v is not None and _mjd_v is not None:
                        try:
                            _sb_r = _rq.get('https://ssp.imcce.fr/webservices/skybot/api/conesearch.php', params={
                                '-ep': f'{float(_mjd_v) + 2400000.5:.6f}',
                                '-ra': f'{float(_ra_v):.6f}',
                                '-dec': f'{float(_dec_v):.6f}',
                                '-rs': '15', '-mime': 'text', '-output': 'object',
                            }, timeout=8)
                            if _sb_r.status_code == 200:
                                if 'No solar system object' in _sb_r.text:
                                    _parts.append('✨ [No Asteroid Match]')
                                else:
                                    _sb_lines = [ln.strip() for ln in _sb_r.text.splitlines() if ln.strip() and not ln.startswith('#')]
                                    _sb_hit = None
                                    for _ln in _sb_lines:
                                        _cols = [c.strip() for c in _ln.split('|')]
                                        if len(_cols) >= 8:
                                            try:
                                                _cd = float(_cols[7])
                                            except Exception:
                                                _cd = 999.0
                                            if _cd <= 15.0 and (_sb_hit is None or _cd < _sb_hit[0]):
                                                _sb_hit = (_cd, _cols[0], _cols[1])
                                    if _sb_hit is not None:
                                        _lbl = f'{_sb_hit[1]} {_sb_hit[2]}'.strip() if _sb_hit[1] != '-' else _sb_hit[2]
                                        _parts.append(f'🪨 [Asteroid: {_lbl} ({_sb_hit[0]:.1f}")]')
                                    else:
                                        _parts.append('✨ [No Asteroid Match]')
                        except Exception:
                            pass
                        try:
                            import csv as _csv, io as _io
                            _wr_r = _rq.get('https://www.wiserep.org/search', params={
                                'ra': f'{float(_ra_v):.6f}', 'decl': f'{float(_dec_v):.6f}',
                                'radius': '5', 'radius_coords': 'arcsec', 'format': 'csv',
                                'display[redshift]': '1', 'display[type]': '1',
                            }, timeout=8)
                            if _wr_r.status_code == 200 and 'IAU name' in _wr_r.text:
                                _rows = list(_csv.DictReader(_io.StringIO(_wr_r.text)))
                                if _rows:
                                    _w0 = _rows[0]
                                    _iau = (_w0.get('IAU name') or '').strip()
                                    _typ = (_w0.get('Obj. Type') or '').strip()
                                    _z = (_w0.get('Redshift') or '').strip()
                                    _w_info = ' '.join(x for x in [_iau, _typ, f'z={_z}' if _z else ''] if x)
                                    if _w_info:
                                        _parts.append(f'🏷️ [WISeREP: {_w_info}]')
                        except Exception:
                            pass
                    _vet_str = ' | '.join(_parts)
                    msg_lines.append('  ↳ ALeRCE Vetting: ' + _vet_str)
                    tg_lines.append('• ALeRCE Vetting: ' + _vet_str)
            except Exception:
                pass
            if ndet_badge:
                tg_lines[0] = f"{ndet_badge} {oid} ({t_str} UTC)"
            if img_path:
                msg_lines.append(f"\n![{oid}]({raw_img})")
            msg = "\n".join(msg_lines)
            tg_msg = "\n".join(tg_lines)
            found_alerts.append(msg)
            sent_alerts.add(ztf_key)
            state["sent_alert_keys"].append(ztf_key)
            send_alert(f"☄️ [ZTF Real-Time Alert] {oid}", tg_msg, image_path=img_path)
            save_state(state)

    # --- 2) กวาดคลัง NASA TESS ต่อจากจุดเดิม + ยืนยันซ้ำ Multi-Sector ---
    eh = ExoplanetHunter()
    scanned_this_run = 0
    attempts = 0
    run_summary = []

    import time as _sw_t; _sw_t0 = _sw_t.time(); _sw_max = int(os.environ.get('SWEEP_MAX_SEC', '600'))
    while scanned_this_run < batch_stars and attempts < 8 and (_sw_t.time() - _sw_t0) < _sw_max:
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
            if (_sw_t.time() - _sw_t0) >= _sw_max:
                print(f'[SWEEP SOFT-STOP] reached {_sw_max}s budget, saving state cleanly')
                break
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
                    continue

                fetched = eh.fetch_tess_lightcurve(star)
                lc = fetched[0] if isinstance(fetched, tuple) else fetched
                if lc is None or len(lc) < 100:
                    continue

                res = eh.search_transit_bls(lc, min_period=0.8, max_period=15.0)
                p = float(res["period_days"])
                t0 = res["t0"]
                dur_d = float(res.get("duration_hr", res.get("duration_hours", 1.5))) / 24.0
                is_clean, snr, folded = check_transit_flatness(lc, p, t0, dur_d)
                run_summary.append((float(snr), star, float(p), bool(is_clean), profile, folded, lc, t0))
                # ตรวจของแปลกแบบไม่เป็นคาบ (Microlensing / Flare / Deep Asymmetric Dip)
                anom_detected_info = None
                if detect_optical_anomalies is not None:
                    try:
                        _t_arr = np.asarray(lc.time.value, dtype=float)
                        _f_arr = np.asarray(lc.flux.value, dtype=float)
                        _anoms = detect_optical_anomalies(_t_arr, _f_arr, bright_sigma=4.5, dip_sigma=5.5)
                        if _anoms:
                            _a = max(_anoms, key=lambda x: abs(x.peak_sigma))
                            anom_detected_info = f"{_a.kind} ({_a.peak_sigma:+.1f}σ @ BTJD={_a.peak_time:.2f})"
                            _anom_key = f"anom:{tic_num}:{_a.peak_time:.1f}"
                            # ตรวจว่าเป็นแสงสะท้อนระดับกล้อง (Near Data Gap / >500σ / เกิดพร้อมดาวอื่นที่ BTJD เดียวกัน ±1.5 วัน)
                            _recent_btjds = state.setdefault("recent_anom_btjds", [])
                            _same_btjd_other = any(
                                abs(float(x[0]) - float(_a.peak_time)) <= 1.5 and int(x[1]) != int(tic_num)
                                for x in _recent_btjds
                                if isinstance(x, (list, tuple)) and len(x) >= 2
                            )
                            _recent_btjds.append([round(float(_a.peak_time), 3), int(tic_num)])
                            if "Near Data Gap" in str(_a.kind):
                                _sup_reason = "NEAR_DATA_GAP"
                            elif abs(float(_a.peak_sigma)) > 500.0:
                                _sup_reason = "EXTREME_SCATTERED_SPIKE"
                            elif _same_btjd_other:
                                _sup_reason = "SPACECRAFT_WIDE_BTJD_CLUSTER"
                            else:
                                _sup_reason = "NONE"

                            # บันทึกทุก anomaly ลง ledger เสมอ (DISCOVER, never silently skip)
                            try:
                                _ledger_rec = {
                                    "ts_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "tic": int(tic_num),
                                    "star": star,
                                    "constellation": (profile or {}).get("constellation", "-"),
                                    "kind": str(_a.kind),
                                    "peak_sigma": round(float(_a.peak_sigma), 2),
                                    "duration_pts": int(_a.duration_pts),
                                    "peak_btjd": round(float(_a.peak_time), 4),
                                    "tg_sent": (_sup_reason == "NONE" and _anom_key not in sent_alerts),
                                    "suppress_reason": _sup_reason,
                                }
                                with open(os.path.join(BASE_DIR, "anomaly_ledger.jsonl"), "a", encoding="utf-8") as _alf:
                                    _alf.write(json.dumps(_ledger_rec, ensure_ascii=False) + "\n")
                            except Exception:
                                pass

                            if _sup_reason != "NONE":
                                print(f"  [anomaly ledger-only] {star}: {_sup_reason} (peak={_a.peak_sigma:+.1f}σ @ BTJD={_a.peak_time:.2f})")
                                save_state(state)
                            elif _anom_key not in sent_alerts:
                                _p_img = f'/tmp/anom_{star.replace(" ", "_")}.png'
                                _win = np.abs(_t_arr - _a.peak_time) <= 0.6
                                if np.sum(_win) >= 5:
                                    _sky, _lbl = None, 'DESI Legacy Survey DR10'
                                    _ara, _adec = (profile or {}).get('ra'), (profile or {}).get('dec')
                                    if _ara is not None and _adec is not None:
                                        from io import BytesIO
                                        from PIL import Image
                                        import requests as _req
                                        try:
                                            _r1 = _req.get(f'https://www.legacysurvey.org/viewer/jpeg-cutout?ra={_ara:.5f}&dec={_adec:.5f}&size=120&layer=ls-dr10&pixscale=0.262', timeout=15)
                                            if _r1.status_code == 200 and len(_r1.content) > 1500:
                                                _a1 = np.array(Image.open(BytesIO(_r1.content)))
                                                if _a1.ndim == 3 and _a1.std() > 3.0:
                                                    _sky = _a1
                                        except Exception:
                                            pass
                                        if _sky is None:
                                            try:
                                                _r2 = _req.get(f'https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS/P/DSS2/color&width=120&height=120&fov=0.03&projection=TAN&coordsys=icrs&ra={_ara:.5f}&dec={_adec:.5f}&format=jpg', timeout=20)
                                                if _r2.status_code == 200 and len(_r2.content) > 1500:
                                                    _a2 = np.array(Image.open(BytesIO(_r2.content)))
                                                    if _a2.ndim == 3 and _a2.std() > 3.0:
                                                        _sky, _lbl = _a2, 'DSS2 Color (All-Sky)'
                                            except Exception:
                                                pass
                                    if _sky is not None:
                                        _fig, (_ax0, _ax) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={'width_ratios': [1, 2.1]}, facecolor='#ffffff')
                                        _ax0.imshow(_sky)
                                        _ax0.scatter([60], [60], s=220, facecolors='none', edgecolors='#dc2626', linewidths=1.5)
                                        _ax0.set_title(_lbl, fontsize=8.5)
                                        _ax0.set_xticks([]); _ax0.set_yticks([])
                                    else:
                                        _fig, _ax = plt.subplots(figsize=(6.4, 3.2), facecolor='#ffffff')
                                    _ax.plot(_t_arr[_win] - _a.peak_time, _f_arr[_win], color='#111111', lw=1.0)
                                    _ax.axvline(0, color='#dc2626', ls='--', lw=0.9, alpha=0.8)
                                    _ax.set_xlabel('Time from peak (days)')
                                    _ax.set_ylabel('Normalized Flux')
                                    _ax.set_title(f'{star} | peak={_a.peak_sigma:+.1f} sigma | {_a.duration_pts} pts', fontsize=9.5)
                                    _ax.grid(True, alpha=0.25)
                                    plt.tight_layout()
                                    plt.savefig(_p_img, dpi=140, facecolor='#ffffff', bbox_inches='tight')
                                    plt.close(_fig)
                                else:
                                    _p_img = None
                                _st_lbl = (profile or {}).get('star_type', 'Star')
                                _cn_lbl = (profile or {}).get('constellation', '-')
                                _msg = (
                                    f'พบสัญญาณแปลกไม่เป็นคาบที่ {star} ({_st_lbl}, {_cn_lbl})\n'
                                    f'- ประเภท: {_a.kind}\n'
                                    f'- ความแรงสูงสุด: {_a.peak_sigma:+.1f} sigma ({_a.duration_pts} จุดข้อมูล)\n'
                                    f'- เวลาพีค: BTJD={_a.peak_time:.3f}'
                                )
                                if is_clean:
                                    _msg += f'\n- ⚠️ หมายเหตุ: ดาวดวงนี้ผ่านเกณฑ์ TESS Transit/EB ด้วย (P={p:.4f}d, SNR={snr:.1f}) — ตรวจสอบว่าไม่ใช่อาร์ติแฟกต์ร่วมกัน'
                                sent_alerts.add(_anom_key)
                                state["sent_alert_keys"].append(_anom_key)
                                send_alert(f'{_a.kind} {star}', _msg, image_path=_p_img)
                                save_state(state)
                    except Exception as _e_an:
                        print(f'  [anomaly skip] {star}: {_e_an}')

                if is_clean:
                    # ด่านยืนยันซ้ำ 2 ขั้นด้วย Multi-Sector (สูงสุด 3 Sectors)
                    ok_m, snr_m, folded_m, n_sec = confirm_multi_sector(star, p, t0, dur_d)
                    if not ok_m:
                        print(f"  - {star}: ไม่ผ่านด่านยืนยัน Multi-Sector (ตัดสัญญาณหลอก)")
                        continue
                    if snr_m is not None:
                        snr = snr_m
                    if folded_m is not None:
                        folded = folded_m

                    depth = float(res.get("depth", 0.0))
                    r_earth = np.sqrt(max(depth, 0.0)) * profile["rad_sun"] * 109.076
                    a_au, teq_k, hz = estimate_teq_hz(p, profile["rad_sun"], profile["mass_sun"], profile["teff_k"])
                    ptype = classify_planet_type(r_earth)
                    if r_earth > 25.0:
                        ptype = "ดาวฤกษ์คู่กลบแสง (Eclipsing Binary)"
                    elif r_earth > 14.0:
                        ptype = "ดาวเคราะห์ก๊าซยักษ์ / ดาวแคระน้ำตาล (Super-Jupiter / Brown Dwarf)"

                    img_name = f"sweep_{tic_num}_{ts}.png"
                    img_path = os.path.join(alerts_dir, img_name)
                    phase_hr = folded.time.value * 24.0
                    flux = folded.flux.value
                    m = np.abs(phase_hr) <= 5.0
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
                    ax.grid(True, which="major", color="#e5e7eb", linewidth=0.5)
                    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.8)
                    ax.scatter(phase_hr[m], flux[m], s=5, alpha=0.4, color="#9ca3af", edgecolors="none", label="TESS 2-min cadence")
                    bins = np.linspace(-5.0, 5.0, 32)
                    bx, by = [], []
                    for b0, b1 in zip(bins[:-1], bins[1:]):
                        sel = (phase_hr >= b0) & (phase_hr < b1)
                        if np.sum(sel) > 2:
                            bx.append(0.5 * (b0 + b1))
                            by.append(np.nanmedian(flux[sel]))
                    ax.plot(bx, by, "-o", markersize=3.5, linewidth=1.4, color="#111111", mfc="#b91c1c", mec="#111111", label="Phase-binned median")
                    ax.set_title(f"{star} — Phase-Folded TESS Light Curve ({n_sec} Sectors)", color="#111111", fontsize=11, pad=8)
                    ax.set_xlabel("Phase (hours)", color="#111111", fontsize=10)
                    ax.set_ylabel("Normalized Flux", color="#111111", fontsize=10)
                    ax.tick_params(colors="#111111", labelsize=9)
                    ax.text(
                        0.03, 0.06, f"$P = {p:.4f}$ d  |  SNR = {snr:.1f}", transform=ax.transAxes,
                        va="bottom", ha="left", fontsize=8.5, color="#111111",
                        bbox=dict(facecolor="#ffffff", edgecolor="#cccccc", boxstyle="square,pad=0.3")
                    )
                    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=8)
                    plt.tight_layout()
                    plt.savefig(img_path, dpi=160, facecolor="#ffffff")
                    flag_tag = ''
                    try:
                        _b_med = np.asarray(by, dtype=float)
                        _b_med = _b_med[np.isfinite(_b_med)]
                        _max_drop = (1.0 - float(np.nanmin(_b_med))) if len(_b_med) > 0 else 0.0
                        _dip_bins = int(np.sum(_b_med < (1.0 - 0.35 * _max_drop))) if _max_drop > 0.005 else 0
                        if len(_b_med) < 3:
                            flag_tag = '⚠️ [Data Gap?] '
                        elif len(_b_med) < 10:
                            flag_tag = '⚠️ [Data Gap / Sparse Bins?] '
                        elif n_sec == 1 and _max_drop > 0.005 and _dip_bins <= 1:
                            flag_tag = '⚠️ [Single-Bin Dip / Gap?] '
                        elif float(np.nanmedian(_b_med)) < 0.9965:
                            flag_tag = '⚠️ [Variable / Baseline Drop?] '
                        elif n_sec == 1 and 13.0 <= p <= 15.0:
                            flag_tag = '⚠️ [13.7d Orbital Alias?] '
                    except Exception:
                        flag_tag = ''
                    plt.close(fig)

                    is_eb = r_earth > 25.0
                    dist_s = f"{profile['dist_ly']:.1f} ปีแสง" if profile["dist_ly"] else "ไม่ทราบระยะ"
                    hz_report = "ระบบดาวฤกษ์คู่ (ไม่ใช้เกณฑ์ HZ ดาวเคราะห์)" if is_eb else f"อุณหภูมิ `{teq_k:.0f} K` → **{hz}**"
                    hz_tg = "• ระบบดาวฤกษ์คู่ (ไม่ใช้เกณฑ์ Habitable Zone ของดาวเคราะห์)" if is_eb else f"• อุณหภูมิ {teq_k:.0f} K → {hz}"
                    msg = (
                        f"- **🚨 [NEW TESS CANDIDATE | {n_sec} Sectors] `{star}`** ({profile['star_type']}, กลุ่มดาว `{profile['constellation']}`, ห่าง `{dist_s}`)\n"
                        f"  ↳ คาบ `{p:.4f}` วัน (`SNR={snr:.1f}`) | **{ptype}** (`~{r_earth:.2f} R_earth`) | {hz_report}\n"
                        f"\n![{star}](https://raw.githubusercontent.com/Gansandis/SkyPlanetHunter/main/alerts/{img_name})"
                    )
                    tess_key = f"tess:{tic_num}"
                    if tess_key not in sent_alerts:
                        state["total_alerts"] += 1
                        found_alerts.append(msg)
                        alert_title = f'{flag_tag}🌟 [Eclipsing Binary] {star}' if is_eb else f'{flag_tag}🪐 [TESS Candidate] {star}'
                        tg_msg = (
                            f'• ข้อมูล: {n_sec} Sectors | {profile["star_type"]} | กลุ่มดาว {profile["constellation"]} | ห่าง {dist_s}\n'
                            f'• คาบ {p:.4f} วัน (SNR={snr:.1f}) | {ptype} (~{r_earth:.2f} R_earth)\n'
                            f'{hz_tg}'
                        )
                        if anom_detected_info:
                            tg_msg += f'\n• ⚠️ หมายเหตุ: ดาวดวงนี้พบสัญญาณผิดปกติในรอบเดียวกัน ({anom_detected_info}) — อาจเป็นอาร์ติแฟกต์ร่วมกัน'
                        sent_alerts.add(tess_key)
                        state["sent_alert_keys"].append(tess_key)
                        send_alert(alert_title, tg_msg, image_path=img_path)
                        try:
                            from centroid_vetter import vet_centroid_from_tic
                            cv_path = f"/tmp/centroid_{tic_num}_{ts}.png"
                            t0_val = float(t0.value) if hasattr(t0, "value") else float(t0)
                            cv = vet_centroid_from_tic(star, period_d=float(p), t0_btjd=t0_val, dur_d=float(dur_d), plot_path=cv_path)
                            if cv.get("status") == "ok":
                                cv_msg = (
                                    f"ผ่าพิกเซล TESS ยืนยันตำแหน่งแสงตกของ {star}\n"
                                    f"- ผลตัดสิน: {cv['verdict']}\n"
                                    f"- ระยะเยื้องจุดแสงตก (Difference Image): {cv['diff_offset_px']:.2f} px ({cv['diff_offset_arcsec']:.1f} arcsec)\n"
                                    f"- การขยับจุดศูนย์กลางแสง (Centroid Shift): {cv['shift_sigma']:.1f}σ"
                                )
                                send_alert(f"🔬 [Pixel Centroid Vetting] {star}", cv_msg, image_path=cv_path)
                        except Exception as e_cv:
                            print(f"[CentroidVetter] skip {star}: {e_cv}")
                        print(f"  [!!!] พบผู้ต้องสงสัยยืนยันแล้ว ({n_sec} Sectors): {star} (P={p:.4f}d, SNR={snr:.1f})")
                        save_state(state)
                else:
                    print(f"  - {star}: ปกติ (SNR={snr:.1f})")
                    if scanned_this_run % 5 == 0:
                        save_state(state)
            except Exception as e:
                print(f"  - {star}: ข้าม ({e})")

        if exhausted_tile:
            state["grid_index"] = (idx + 1) % len(grid)

    # --- 3) Daily Heartbeat (ส่งสรุปสถานะเข้า Telegram วันละ 1 ครั้ง) ---
    state["last_heartbeat_date"] = today_str
    run_summary.sort(key=lambda x: x[0], reverse=True)
    top_lines_list = []
    for v, s, per, ok, prof, _, _, _ in run_summary[:5]:
        prof = prof or {}
        stype = prof.get("star_type") or "ดาวฤกษ์"
        const = prof.get("constellation") or "-"
        d_ly = prof.get("dist_ly")
        d_txt = f"{d_ly:.0f} ปีแสง" if d_ly else "ไม่ทราบระยะ"
        tag = " [ผ่านเกณฑ์!]" if ok and v >= 7.0 else " — ปกติ"
        top_lines_list.append(f"• {s} ({stype} | กลุ่มดาว {const} | {d_txt}) SNR={v:.1f}, คาบ {per:.2f} วัน{tag}")
    top_lines = "\n".join(top_lines_list) if top_lines_list else "• ไม่มีข้อมูลดาวในรอบนี้"

    hourly_img = None
    if run_summary:
        try:
            import re as _re
            bv, bs, bper, bok, bprof, bfold, blc, bt0 = run_summary[0]
            if bfold is None and blc is not None:
                bfold = blc.fold(period=bper, epoch_time=bt0)
            if bfold is not None:
                bprof = bprof or {}
                b_stype_raw = bprof.get("star_type") or "Star"
                b_stype = _re.sub(r"[^A-Za-z0-9\-\s/]+", "", b_stype_raw).strip() or "Star"
                b_const = bprof.get("constellation") or "-"
                b_dly = bprof.get("dist_ly")
                b_dtxt = f"{b_dly:.0f} ly" if b_dly else "N/A"
                b_ra, b_dec = bprof.get("ra"), bprof.get("dec")

                sky_img = None
                sky_label = 'DESI Legacy Survey DR10'
                if b_ra is not None and b_dec is not None:
                    from io import BytesIO
                    from PIL import Image
                    import requests
                    # 1) พยายามดึง DESI Legacy Survey DR10 ก่อน
                    try:
                        ls_url = (
                            f"https://www.legacysurvey.org/viewer/jpeg-cutout"
                            f"?ra={b_ra:.5f}&dec={b_dec:.5f}&size=120&layer=ls-dr10&pixscale=0.262"
                        )
                        rr = requests.get(ls_url, timeout=15)
                        if rr.status_code == 200 and len(rr.content) > 1500:
                            arr = np.array(Image.open(BytesIO(rr.content)))
                            if arr.ndim == 3 and arr.std() > 3.0:
                                sky_img = arr
                                sky_label = 'DESI Legacy Survey DR10'
                    except Exception as e_dr10:
                        print(f"  [cutout] DR10 fail ({e_dr10}) -> fallback DSS2")
                    # 2) แยก try/except อิสระ: ถ้า DR10 ไม่มี/ล่ม/timeout ให้ดึง DSS2 Color เสมอ
                    if sky_img is None:
                        try:
                            dss_url = (
                                f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
                                f"?hips=CDS/P/DSS2/color&width=120&height=120&fov=0.03&projection=TAN"
                                f"&coordsys=icrs&ra={b_ra:.5f}&dec={b_dec:.5f}&format=jpg"
                            )
                            rr2 = requests.get(dss_url, timeout=20)
                            if rr2.status_code == 200 and len(rr2.content) > 1500:
                                arr2 = np.array(Image.open(BytesIO(rr2.content)))
                                if arr2.ndim == 3 and arr2.std() > 3.0:
                                    sky_img = arr2
                                    sky_label = 'DSS2 Color (All-Sky)'
                        except Exception as e_dss:
                            print(f"  [cutout] DSS2 fail ({e_dss})")

                phase_hr = np.asarray(bfold.time.value, dtype=float) * 24.0
                flux = np.asarray(bfold.flux.value, dtype=float)
                m = np.isfinite(phase_hr) & np.isfinite(flux) & (np.abs(phase_hr) <= 5.0)
                if np.sum(m) < 5:
                    m = np.isfinite(phase_hr) & np.isfinite(flux)
                p_min, p_max = float(np.min(phase_hr[m])), float(np.max(phase_hr[m]))
                bins = np.linspace(p_min, p_max, 32)
                bx, by = [], []
                for b0, b1 in zip(bins[:-1], bins[1:]):
                    sel = m & (phase_hr >= b0) & (phase_hr < b1)
                    if np.sum(sel) > 2:
                        bx.append(0.5 * (b0 + b1))
                        by.append(np.nanmedian(flux[sel]))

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
                if sky_img is not None:
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1, 1.85]}, facecolor="#ffffff")
                    ax1.imshow(sky_img)
                    h_im, w_im = sky_img.shape[:2]
                    circ = plt.Circle((w_im / 2, h_im / 2), 8, color="#ef4444", fill=False, lw=1.3)
                    ax1.add_patch(circ)
                    ax1.set_title(sky_label, color="#111111", fontsize=10, pad=6)
                    ax1.set_xticks([])
                    ax1.set_yticks([])
                    for sp in ax1.spines.values():
                        sp.set_edgecolor("#111111")
                        sp.set_linewidth(1.0)
                else:
                    fig, ax2 = plt.subplots(figsize=(7.6, 4.2), facecolor="#ffffff")

                ax2.set_facecolor("#ffffff")
                ax2.grid(True, which="major", color="#e5e7eb", linewidth=0.5)
                ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=0.8)
                ax2.scatter(phase_hr[m], flux[m], s=5, alpha=0.4, color="#9ca3af", edgecolors="none", label="TESS 2-min cadence")
                if bx:
                    ax2.plot(bx, by, "-o", markersize=3.5, linewidth=1.4, color="#111111", mfc="#b91c1c", mec="#111111", label="Phase-binned median")
                ax2.set_title(f"{bs} | {b_stype} ({b_const}, {b_dtxt})", color="#111111", fontsize=10.5, pad=6)
                ax2.set_xlabel("Phase (hours)", color="#111111", fontsize=10)
                ax2.set_ylabel("Normalized Flux", color="#111111", fontsize=10)
                ax2.tick_params(colors="#111111", labelsize=9)
                ax2.text(
                    0.03, 0.06, f"$P = {bper:.2f}$ d  |  SNR = {bv:.1f}", transform=ax2.transAxes,
                    va="bottom", ha="left", fontsize=8.5, color="#111111",
                    bbox=dict(facecolor="#ffffff", edgecolor="#cccccc", boxstyle="square,pad=0.3")
                )
                ax2.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cccccc", fontsize=8)
                plt.tight_layout()
                hourly_img = "/tmp/hourly_best.png"
                plt.savefig(hourly_img, dpi=160, facecolor="#ffffff")
                plt.close(fig)
        except Exception as e_plot:
            print(f"[HourlyPlot] skip: {e_plot}")
            hourly_img = None

    status_line = (
        f"🚨 พบผู้ต้องสงสัยผ่านเกณฑ์ {len(found_alerts)} รายการ!"
        if found_alerts else "✅ ยังไม่พบวัตถุแปลกปลอมที่ผ่านเกณฑ์"
    )
    t_scanned = state["total_scanned"]
    g_idx = state["grid_index"]
    g_len = len(grid)
    nasa_cmp_line = ""
    if run_summary:
        try:
            from astropy.time import Time as _Time
            _, _bs, _, _, _bprof, _, _blc, _ = run_summary[0]
            _t_last = _Time(float(np.nanmax(_blc.time.value)) + 2457000.0, format="jd").iso[:10] if _blc is not None else "?"
            _t_first = _Time(float(np.nanmin(_blc.time.value)) + 2457000.0, format="jd").iso[:10] if _blc is not None else "?"
            _n_txt = "ยังไม่พบในคลัง NASA"
            try:
                _ni = check_nasa_archive((_bprof or {}).get("ra"), (_bprof or {}).get("dec"), (_bprof or {}).get("tic_id") or _bs)
                _nc = len(_ni.get("confirmed", [])) if isinstance(_ni, dict) else 0
                _nt = len(_ni.get("toi", [])) if isinstance(_ni, dict) else 0
                if _nc > 0 or _nt > 0:
                    _n_txt = f"NASA ยืนยันแล้ว {_nc} ดวง / TOI {_nt}"
            except Exception:
                pass
            nasa_cmp_line = f"ข้อมูล NASA TESS ({_bs}): {_t_first} ถึง {_t_last} | {_n_txt}\n"
        except Exception:
            nasa_cmp_line = ""
    report_msg = (
        f"{status_line}\n"
        f"รอบนี้ +{scanned_this_run} ดวง (สะสม {t_scanned:,} ดวง | กริด {g_idx}/{g_len})\n"
        f"{nasa_cmp_line}\n"
        f"ดาวเด่นสุด 5 อันดับในรอบนี้:\n{top_lines}"
    )
    send_alert("🛰️ Sky Planet Hunter — รายงานรอบสแกน", report_msg, image_path=hourly_img)

    save_state(state)

    if found_alerts:
        report_lines.append("## 🚨 รายการผู้ต้องสงสัยที่ผ่านด่านคัดกรองระดับ NASA (รอตรวจด้วยตาเปล่า)")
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
    n = int(os.getenv("SWEEP_BATCH", "15"))
    run_archive_sweep(batch_stars=n, ztf_limit=3)
