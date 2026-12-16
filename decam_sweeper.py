import os
import sys
import json
from datetime import datetime, timezone
from astropy.coordinates import SkyCoord
import astropy.units as u

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from hunt import run_blind_hunt
from notifier import send_alert

STATE_PATH = os.path.join(BASE_DIR, "decam_sweep_state.json")


def build_ecliptic_grid():
    """สร้างตารางพิกัดตามแนวสุริยวิถี (Ecliptic Plane) ซึ่งเป็นแหล่งรวมดาวเคราะห์น้อยและดาวเคราะห์แคระ"""
    grid = []
    for lat in [0.0, 2.0, -2.0]:
        for lon in range(0, 360, 2):
            c = SkyCoord(lon=lon * u.deg, lat=lat * u.deg, frame="geocentrictrueecliptic").icrs
            grid.append((round(float(c.ra.deg), 4), round(float(c.dec.deg), 4)))
    return grid


def load_decam_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"grid_index": 0, "fields_scanned": 0, "unknown_found": 0, "last_run_utc": None}


def save_decam_state(state):
    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def run_decam_ecliptic_sweep(batch_fields: int = 3, max_frames: int = 6, v_max: float = 115.0):
    """รันกวาดภาพ DECam 4m ทีละชุดบน Colab GPU โดยจำตำแหน่งล่าสุดใน decam_sweep_state.json"""
    state = load_decam_state()
    grid = build_ecliptic_grid()
    out_dir = os.path.join(BASE_DIR, "hunt_results")
    os.makedirs(out_dir, exist_ok=True)

    for _ in range(batch_fields):
        idx = state["grid_index"] % len(grid)
        ra, dec = grid[idx]
        print(f"\n========== [DECam Ecliptic Grid #{idx}/{len(grid)}] RA={ra}, Dec={dec} ==========")
        cands = run_blind_hunt(
            ra_deg=ra, dec_deg=dec, max_frames=max_frames, v_max=v_max,
            snr_thresh=7.0, ai_thresh=0.75, out_dir=out_dir
        )
        state["grid_index"] = (idx + 1) % len(grid)
        state["fields_scanned"] += 1

        for c in cands:
            if "UNKNOWN" in c.get("status", ""):
                state["unknown_found"] += 1
                msg = (
                    f"DECam 4m พบผู้ต้องสงสัยใหม่ `{c['desig']}` ที่ RA={c['ras'][0]:.5f}, Dec={c['decs'][0]:.5f}\n"
                    f"SNR={c['snr']:.1f} | AI={c['ai_prob']*100:.1f}% | v=({c['vx']:+.1f}, {c['vy']:+.1f}) px/hr"
                )
                send_alert("☄️ [DECam Sweeper] พบวัตถุเคลื่อนที่ปริศนา!", msg, image_path=c.get("plate_path"))

        save_decam_state(state)

    print(f"\nสรุป DECam Sweeper: กวาดสะสมแล้ว {state['fields_scanned']} สนาม | พบ Unknown {state['unknown_found']} ดวง")


if __name__ == "__main__":
    run_decam_ecliptic_sweep(batch_fields=2)
