import os
import json
import datetime
from ttv_hunter import analyze_ttv, analyze_ttv_from_tic, fetch_known_planet_ephem
from orbit_linker import scan_ztf_moving_candidates
from notifier import send_alert

STATE_FILE = "deep_state.json"

# รายชื่อดาวเคราะห์ TESS สว่างหลาย Sector สำหรับตรวจหา "ดาวเคราะห์ล่องหน" ด้วย TTV วนไปทีละรอบ
TTV_WATCHLIST = [
    ("TOI-216", "TIC 55652896"),
    ("WASP-47", "TIC 102264230"),
    ("WASP-148", "TIC 284475976"),
    ("L 98-59", "TIC 307210830"),
    ("TOI-270", "TIC 259377017"),
    ("TOI-178", "TIC 251848941"),
    ("TOI-1266", "TIC 467179528"),
    ("TOI-700", "TIC 150428135"),
    ("HD 21749", "TIC 279741379"),
    ("Pi Mensae", "TIC 261136679"),
    ("AU Mic", "TIC 441420236"),
    ("TOI-561", "TIC 377064495"),
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"ttv_index": 0, "alerted_ttv": [], "alerted_oids": []}


def save_state(st):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def main():
    st = load_state()
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M")
    os.makedirs("alerts", exist_ok=True)

    # --- 1) TTV Hidden-Planet Check (รอบละ 1 ระบบ เพื่อไม่ให้เกินเวลา GitHub Actions) ---
    idx = st.get("ttv_index", 0) % len(TTV_WATCHLIST)
    name, tic = TTV_WATCHLIST[idx]
    st["ttv_index"] = (idx + 1) % len(TTV_WATCHLIST)
    print(f"[DeepHunter/TTV] กำลังวัดการแกว่งวงโคจร O-C ของ {name} ({tic}) ...")
    try:
        plot_p = f"/tmp/ttv_{idx}_{ts}.png"
        res = None
        try:
            ephems = sorted(fetch_known_planet_ephem(name), key=lambda x: x["period_d"])
            for ep in ephems:
                cand_res = analyze_ttv(
                    tic,
                    period_d=ep["period_d"],
                    t0_btjd=ep["t0_btjd"],
                    dur_d=ep["dur_d"],
                    max_sectors=6,
                    plot_path=plot_p,
                )
                if cand_res.get("status") == "ok":
                    res = cand_res
                    if cand_res.get("is_ttv_candidate"):
                        break
        except Exception:
            res = None
        if res is None:
            res = analyze_ttv_from_tic(tic, max_sectors=6, plot_path=plot_p)
        print(f"  -> ผลลัพธ์: {res}")
        if res.get("is_ttv_candidate") and tic not in st.get("alerted_ttv", []):
            st.setdefault("alerted_ttv", []).append(tic)
            star_line = f"{name} ({tic})"
            nasa_line = "คลัง NASA: ไม่สามารถเชื่อมต่อชั่วคราว"
            try:
                from discovery_engine import get_star_profile, check_nasa_archive
                prof = get_star_profile(tic) or {}
                stype = prof.get("star_type") or "ดาวฤกษ์"
                const = prof.get("constellation") or "-"
                d_ly = prof.get("dist_ly")
                d_txt = f"{d_ly:.1f} ปีแสง" if d_ly else "ไม่ทราบระยะ"
                star_line = f"{name} ({tic}) — {stype} | กลุ่มดาว {const} | ห่าง {d_txt}"
                nasa_info = check_nasa_archive(prof.get("ra"), prof.get("dec"), prof.get("tic_id") or tic)
                n_conf = len(nasa_info.get("confirmed", [])) if isinstance(nasa_info, dict) else 0
                n_toi = len(nasa_info.get("toi", [])) if isinstance(nasa_info, dict) else 0
                if n_conf > 0 or n_toi > 0:
                    nasa_line = f"เทียบคลัง NASA: ยืนยันแล้ว {n_conf} ดวง / TOI {n_toi} รายการ"
                else:
                    nasa_line = "เทียบคลัง NASA: ยังไม่มีรายการยืนยันในคลัง"
            except Exception:
                pass
            t_range = f"{res.get('t_first_utc', '?')} ถึง {res.get('t_last_utc', '?')} ({res.get('n_sectors', '?')} Sectors)"
            msg = (
                f"{star_line}\n"
                f"- ข้อมูล NASA TESS: {t_range}\n"
                f"- {nasa_line}\n"
                f"- คาบวงโคจรที่วัดได้: {res['fitted_period_d']:.5f} วัน ({res['n_transits']} รอบ)\n"
                f"- แอมพลิจูด O-C: ±{res['max_amp_min']:.1f} นาที | red-chi2 = {res['red_chi2']:.2f} (p = {res['p_value']:.2e})"
            )
            send_alert(f"🌀 [TTV Gravity Alert] {name}", msg, image_path=plot_p)
    except Exception as e:
        print(f"[DeepHunter/TTV] skip {name}: {e}")

    # --- 2) ZTF Archival Moving-Object Orbit Linker + Ephemeris Prediction ---
    print("[DeepHunter/OrbitLinker] กำลังค้นหาวัตถุเคลื่อนที่ไร้ชื่อใน ZTF และเชื่อมวงโคจร 2-Body ...")
    try:
        links = scan_ztf_moving_candidates(max_objects=10)
        print(f"  -> พบวัตถุไร้ชื่อที่เชื่อมวงโคจรสำเร็จ: {len(links)} รายการ")
        for lk_obj in links:
            oid = lk_obj["oid"]
            if oid in st.get("alerted_oids", []):
                continue
            st.setdefault("alerted_oids", []).append(oid)
            el = lk_obj["elements"]
            e0 = lk_obj["ephemeris"][0]
            e1 = lk_obj["ephemeris"][1]
            linked_s = " → ".join(lk_obj.get("linked_oids", [oid])[:4])
            spd_s = f"{lk_obj.get('speed_arcsec_hr', 0):.1f}\"/ชม."
            msg = (
                f"เชื่อมวงโคจรวัตถุเคลื่อนที่ไร้ชื่อใน SkyBoT สำเร็จ: {linked_s}\n"
                f"- ประเภทวงโคจร: {el['orbit_class']} | ความเร็ว: {spd_s}\n"
                f"- องค์ประกอบ: a={el['a_au']:.3f} AU, e={el['e']:.3f}, i={el['inc_deg']:.2f}°, q={el['q_au']:.3f} AU\n"
                f"- ความแม่นยำ (RMS): {lk_obj['rms_arcsec']:.2f}\" ({lk_obj['n_obs']} จุดใน {lk_obj['span_days']:.2f} วัน)\n"
                f"- พิกัดทำนายวันนี้ ({e0['iso_utc']} UTC): RA={e0['ra_deg']:.5f}, Dec={e0['dec_deg']:+.5f} (Δ={e0['delta_au']:.2f} AU)\n"
                f"- พิกัดพรุ่งนี้ ({e1['iso_utc']} UTC): RA={e1['ra_deg']:.5f}, Dec={e1['dec_deg']:+.5f}"
            )
            send_alert(f"☄️ [Uncatalogued Orbit Linked] {oid}", msg)
    except Exception as e:
        print(f"[DeepHunter/OrbitLinker] skip: {e}")

    save_state(st)


if __name__ == "__main__":
    main()
