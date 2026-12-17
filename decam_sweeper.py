import os
import json
from hunt import run_blind_hunt
from notifier import send_alert

STATE_FILE = "decam_sweep_state.json"

# ศูนย์กลางโซนสำรวจลึก DECam ที่มีภาพถ่ายต่อเนื่องหลายเฟรมในคืนเดียวกันจริง
DEEP_CENTERS = [
    ("COSMOS", 150.12, 2.21),
    ("DES-SN-X1", 34.47, -4.93),
    ("DES-SN-X2", 35.66, -6.41),
    ("DES-SN-X3", 36.45, -4.60),
    ("DES-SN-S1", 42.82, -0.25),
    ("DES-SN-S2", 41.19, -0.99),
    ("DES-SN-C1", 54.27, -27.11),
    ("DES-SN-C2", 54.27, -29.09),
    ("DEEP-Ecliptic-A", 215.50, -13.20),
    ("DEEP-Ecliptic-B", 328.50, -12.80),
]


def build_decam_deep_grid():
    """แตกรายการช่องย่อย 3x3 รอบแต่ละโซนสำรวจลึก (รวม 90 สนามลึก)"""
    tiles = []
    offsets = [(-0.25, -0.25), (0.0, -0.25), (0.25, -0.25),
               (-0.25,  0.00), (0.0,  0.00), (0.25,  0.00),
               (-0.25,  0.25), (0.0,  0.25), (0.25,  0.25)]
    for name, ra0, dec0 in DEEP_CENTERS:
        for i, (dra, ddec) in enumerate(offsets, 1):
            tiles.append((f"{name}-T{i}", round(ra0 + dra, 4), round(dec0 + ddec, 4)))
    return tiles


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"tile_index": 0, "total_fields": 0, "total_unknowns": 0}


def save_state(st):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)


def run_decam_ecliptic_sweep(batch_fields: int = 3, max_frames: int = 8, v_max: int = 12, out_dir: str = "decam_alerts"):
    os.makedirs(out_dir, exist_ok=True)
    grid = build_decam_deep_grid()
    st = load_state()

    for _ in range(batch_fields):
        idx = st["tile_index"] % len(grid)
        name, ra, dec = grid[idx]
        st["tile_index"] = (idx + 1) % len(grid)
        st["total_fields"] += 1
        print(f"\n========== [DECam Deep #{idx}/{len(grid)}] {name} | RA={ra}, Dec={dec} ==========")
        try:
            cands = run_blind_hunt(
                ra_deg=ra,
                dec_deg=dec,
                max_frames=max_frames,
                v_max=v_max,
                snr_thresh=6.0,
                ai_thresh=0.65,
                out_dir=out_dir,
            )
        except Exception as e_hunt:
            print(f"  [SKIP] ไม่พบชุดภาพต่อเนื่องหรือเซิร์ฟเวอร์ขัดข้อง ({name}): {e_hunt}")
            cands = []

        unknowns = [c for c in (cands or []) if not c.get("known_name")]
        st["total_unknowns"] += len(unknowns)
        for u in unknowns:
            msg = (
                f"พบวัตถุเคลื่อนที่ไร้ชื่อใน SkyBoT ที่สนาม {name}!\n"
                f"- พิกัด: RA={u.get('ra', ra):.5f}, Dec={u.get('dec', dec):.5f}\n"
                f"- SNR={u.get('snr', 0):.1f} | AI Real={u.get('ai_prob', 0)*100:.1f}%"
            )
            send_alert(f"☄️ [DECam Unknown Moving Object] {name}", msg, image_path=u.get("vet_image"))
        save_state(st)

    print(f"\nสรุป DECam Deep Sweeper: กวาดสะสมแล้ว {st['total_fields']} สนาม | พบ Unknown {st['total_unknowns']} ดวง")


if __name__ == "__main__":
    run_decam_ecliptic_sweep(batch_fields=10)
