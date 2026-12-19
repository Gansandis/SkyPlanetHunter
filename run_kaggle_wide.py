"""
run_kaggle_wide.py
------------------
Kaggle GPU T4 x2 runner for Sky Planet Hunter (250 fields = 10 DEEP_CENTERS x 5x5).
- Resumes cleanly from field #84/250 (via sky_hunter_gpu_fast.slice_fields_for_resume)
- Supports dual-GPU sharding (WORKER_ID=0/1, NUM_WORKERS=2)
- Sends Telegram progress pings every 15 fields and wraps each field in try/except
"""

from __future__ import annotations

try:
    import os as _os
    from kaggle_secrets import UserSecretsClient
    _sc = UserSecretsClient()
    for _k in ('TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID'):
        if not _os.environ.get(_k):
            _v = _sc.get_secret(_k)
            if _v:
                _os.environ[_k] = _v
except Exception:
    pass


import os
import time
import torch

from decam_sweeper import DEEP_CENTERS
from hunt import run_blind_hunt
from notifier import send_alert
from sky_hunter_gpu_fast import (
    slice_fields_for_resume,
    shard_fields_for_dual_gpu,
    build_full360_velocity_grid,
)


def build_decam_wide_grid_250():
    """Build 10 DEEP_CENTERS x 5x5 = 250 fields."""
    offsets_1d = [-0.50, -0.25, 0.00, 0.25, 0.50]
    tiles = []
    for name, ra0, dec0 in DEEP_CENTERS:
        i = 1
        for ddec in offsets_1d:
            for dra in offsets_1d:
                tiles.append((f"{name}-W{i:02d}", round(ra0 + dra, 4), round(dec0 + ddec, 4)))
                i += 1
    return tiles


def main():
    start_field = int(os.environ.get("SPH_START_FIELD", "84"))   # 1-based (#84/250)
    worker_id = int(os.environ.get("SPH_WORKER_ID", "0"))
    num_workers = int(os.environ.get("SPH_NUM_WORKERS", "1"))    # set 2 to shard across T4 x2
    max_frames = int(os.environ.get("SPH_MAX_FRAMES", "8"))
    v_max = int(os.environ.get("SPH_V_MAX", "12"))
    ping_every = int(os.environ.get("SPH_PING_EVERY", "15"))
    out_dir = os.environ.get("SPH_OUT_DIR", "decam_wide_alerts")
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_fields = build_decam_wide_grid_250()
    pending = slice_fields_for_resume(all_fields, start_field_number=start_field)
    my_fields = shard_fields_for_dual_gpu(pending, worker_id=worker_id, num_workers=num_workers)
    n_vels = len(build_full360_velocity_grid())

    print(
        f"[run_kaggle_wide] device={device} | total={len(all_fields)} | "
        f"resume_from=#{start_field} | worker={worker_id}/{num_workers} ({len(my_fields)} fields) | "
        f"full360_vels={n_vels}",
        flush=True,
    )

    t0 = time.time()
    total_unknowns = 0
    total_skipped = 0
    total_loaded = 0

    for k, (name, ra, dec) in enumerate(my_fields, 1):
        elapsed_min = (time.time() - t0) / 60.0
        print(f"\n=== [{k}/{len(my_fields)}] {name} | RA={ra}, Dec={dec} | {elapsed_min:.1f} min ===", flush=True)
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
            total_loaded += 1
        except Exception as e:
            total_skipped += 1
            print(f"  [SKIP] {name}: {e}", flush=True)
            cands = []

        unknowns = [c for c in (cands or []) if not c.get("known_name")]
        total_unknowns += len(unknowns)
        for u in unknowns:
            msg = (
                f"พบวัตถุเคลื่อนที่ไร้ชื่อที่สนาม {name}!\n"
                f"- พิกัด: RA={u.get('ra', ra):.5f}, Dec={u.get('dec', dec):.5f}\n"
                f"- SNR={u.get('snr', 0):.1f} | AI Real={u.get('ai_prob', 0)*100:.1f}%"
            )
            try:
                send_alert(f"☄️ [DECam Wide Unknown] {name}", msg, image_path=u.get("vet_image"))
            except Exception as e_tg:
                print(f"  [TG ERR] {e_tg}", flush=True)

        if k % ping_every == 0 or k == len(my_fields):
            try:
                send_alert(
                    f"📡 อัปเดต DECam Wide GPU ({k}/{len(my_fields)} สนาม | {(time.time()-t0)/60:.0f} นาที)",
                    f"Worker {worker_id}/{num_workers} | โหลดครบ: {total_loaded} | ข้าม: {total_skipped} | Unknown: {total_unknowns}",
                )
            except Exception as e_tg:
                print(f"  [TG ERR] {e_tg}", flush=True)

    print(
        f"\n✅ จบรอบ DECam Wide GPU: {total_loaded} โหลด | {total_skipped} ข้าม | "
        f"{total_unknowns} Unknown | ใช้เวลา {(time.time()-t0)/60:.1f} นาที",
        flush=True,
    )


if __name__ == "__main__":
    main()
