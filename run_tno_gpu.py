from __future__ import annotations

try:
    import os as _os
    from kaggle_secrets import UserSecretsClient
    _sc = UserSecretsClient()
    for _k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if not _os.environ.get(_k):
            _v = _sc.get_secret(_k)
            if _v:
                _os.environ[_k] = _v
except Exception:
    pass

import os
import time
import numpy as np
import torch
from decam_sweeper import DEEP_CENTERS
from tno_multinight import fetch_multinight_decam
from tno_deep_stack_gpu import build_velocity_grid, run_multinight_digital_tracking
from notifier import send_alert


def build_grid_fields(centers, half=2, step=0.25):
    fields = []
    for name, ra0, dec0 in centers:
        idx = 1
        for iy in range(-half, half + 1):
            for ix in range(-half, half + 1):
                fields.append((f"{name}-W{idx:02d}", round(ra0 + ix * step, 4), round(dec0 + iy * step, 4)))
                idx += 1
    return fields


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start_field = int(os.environ.get("SPH_START_FIELD", "1"))
    worker_id = int(os.environ.get("SPH_WORKER_ID", "0"))
    num_workers = int(os.environ.get("SPH_NUM_WORKERS", "1"))
    stack_snr = float(os.environ.get("SPH_TNO_SNR", "5.2"))

    all_fields = build_grid_fields(DEEP_CENTERS)
    rem = all_fields[max(0, start_field - 1):]
    my_fields = [f for i, f in enumerate(rem) if i % num_workers == worker_id]
    vels = build_velocity_grid(v_min_px_hr=0.08, v_max_px_hr=1.5, v_step_px_hr=0.10, angle_step_deg=15.0)
    print(f"[run_tno_gpu] device={device} | fields={len(my_fields)}/{len(all_fields)} | worker={worker_id}/{num_workers} | vels={len(vels)}")

    t_start = time.time()
    n_ok = n_skip = n_hits = 0
    for i, (fname, ra, dec) in enumerate(my_fields, 1):
        el_min = (time.time() - t_start) / 60.0
        print(f"\n=== [{i}/{len(my_fields)}] {fname} | RA={ra}, Dec={dec} | {el_min:.1f} min ===")
        try:
            res = fetch_multinight_decam(ra, dec)
            if not res or res[0] is None:
                n_skip += 1
                print("  [SKIP] no multi-night cadence")
                continue
            imgs, mjds = res[0], res[1]
            arr = np.asarray(imgs, dtype=np.float32)
            t_arr = np.asarray(mjds, dtype=np.float64)
            if arr.ndim != 3 or arr.shape[0] < 3:
                n_skip += 1
                continue
            cands = run_multinight_digital_tracking(
                arr, t_arr,
                vel_grid=vels,
                stack_snr_thresh=stack_snr,
                drop_top=1,
                per_night_sigma=1.5,
                max_empty_in_bounds=1 if arr.shape[0] >= 5 else 0,
                edge_margin=12,
                device=device,
            )
            n_ok += 1
            for c in cands:
                n_hits += 1
                msg = (
                    f"{fname} | RA={ra}, Dec={dec}\n"
                    f"pos=({c.x0:.1f},{c.y0:.1f}) | v=({c.vx_px_hr:+.3f},{c.vy_px_hr:+.3f}) px/hr\n"
                    f"stack_SNR={c.stack_snr:.2f} | nights={c.detected_nights}/{c.in_bounds_nights} | pass={c.passed_continuity}"
                )
                print("  [HIT]", msg.replace("\n", " | "))
                if c.passed_continuity:
                    send_alert(f"🧊 [TNO GPU Digital Track] {fname}", msg, topic="tno")
        except Exception as e:
            n_skip += 1
            print(f"  [SKIP] {fname}: {e}")

        if i % 15 == 0 or i == len(my_fields):
            send_alert(
                f"📊 [TNO GPU Progress] {i}/{len(my_fields)}",
                f"loaded={n_ok} | skipped={n_skip} | hits={n_hits} | elapsed={(time.time()-t_start)/60:.1f} min",
                topic="tno",
            )

    print(f"\n✅ TNO GPU Done: loaded={n_ok} | skipped={n_skip} | hits={n_hits} | {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
