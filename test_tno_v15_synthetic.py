"""
test_tno_v15_synthetic.py — ฉีด TNO สังเคราะห์ (วงโคจรวงกลมจริงที่ระยะ 40/90 AU) แล้วดูว่า
prior_velocity_grid + run_multinight_digital_tracking (V15) กู้คืนความเร็ว/ตำแหน่งได้หรือไม่
และพิสูจน์ว่ากริดเดิมของ V14 (0.08-1.5 px/ชม.) กู้ไม่ได้

ใช้: python3 test_tno_v15_synthetic.py [--fast]
"""
import math
import sys
import time

import numpy as np

from orbit_linker import MU_SUN, _earth_helio_posvel, _radec_to_unit
from tno_deep_stack_gpu import build_velocity_grid, run_multinight_digital_tracking
from tno_velocity_prior import N_ECL, _pm_to_pixel_rates, _sky_basis, prior_velocity_grid

RA, DEC, MJD0 = 35.27, -6.37, 56540.0


def true_velocity_px_hr(delta_au, s=(0.95, 0.10, 0.10)):
    """ความเร็ว px/ชม. ของวัตถุสมมติที่ระยะ delta (ไม่ใช่เซลล์กริดพอดี)"""
    r_e, v_e = _earth_helio_posvel(MJD0)
    u = _radec_to_unit(RA, DEC)
    e_ra, e_dec = _sky_basis(RA, DEC)
    r_vec = r_e + delta_au * u
    r_h = float(np.linalg.norm(r_vec))
    r_hat = r_vec / r_h
    t_hat = np.cross(N_ECL, r_hat)
    t_hat /= np.linalg.norm(t_hat)
    v_obj = math.sqrt(MU_SUN / r_h) * (s[0] * t_hat + s[1] * r_hat + s[2] * N_ECL)
    v_perp = (v_obj - v_e) - np.dot(v_obj - v_e, u) * u
    vx, vy = _pm_to_pixel_rates([np.dot(v_perp, e_ra) / delta_au], [np.dot(v_perp, e_dec) / delta_au], RA, DEC)
    return float(vx[0]), float(vy[0])


def make_frames(size, mjds, x_start, y_start, vx, vy, amp, seed):
    rng = np.random.default_rng(seed)
    n = len(mjds)
    imgs = rng.normal(0.0, 1.0, size=(n, size, size)).astype(np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        dt = (mjds[i] - mjds[0]) * 24.0
        cx, cy = x_start + vx * dt, y_start + vy * dt
        x_lo, x_hi = int(cx) - 8, int(cx) + 9
        y_lo, y_hi = int(cy) - 8, int(cy) + 9
        if 0 <= x_lo and x_hi < size and 0 <= y_lo and y_hi < size:
            sl = (slice(y_lo, y_hi), slice(x_lo, x_hi))
            imgs[i][sl] += amp * np.exp(-((xx[sl] - cx) ** 2 + (yy[sl] - cy) ** 2) / (2 * 1.7 ** 2))
    return imgs


def run_case(delta_au, offsets_days, size, label, seed=1):
    mjds = MJD0 + np.asarray(offsets_days, dtype=float)
    span = float(mjds[-1] - mjds[0])
    vx, vy = true_velocity_px_hr(delta_au)
    total = np.array([vx, vy]) * span * 24.0
    x_start = size / 2 - total[0] / 2
    y_start = size / 2 - total[1] / 2
    assert 24 < x_start < size - 24 and 24 < y_start < size - 24, f"frame too small ({total})"
    imgs = make_frames(size, mjds, x_start, y_start, vx, vy, amp=4.5, seed=seed)

    t0 = time.time()
    grid, info = prior_velocity_grid(RA, DEC, MJD0, span, max_disp_px=0.95 * size)
    print(f"\n[{label}] delta={delta_au} AU true v=({vx:+.3f},{vy:+.3f}) px/hr |v|={math.hypot(vx, vy):.2f} span={span:.1f}d "
          f"disp={np.hypot(*total):.0f}px | grid cells={info['n_cells']} dv={info['dv']:.4f} {info['tag']}")
    cands = run_multinight_digital_tracking(imgs, mjds, vel_grid=grid, stack_snr_thresh=5.5, drop_top=1,
                                            max_empty_in_bounds=1 if len(mjds) >= 5 else 0, edge_margin=16,
                                            device="cpu", refine_dv=info["dv"])
    dt_run = time.time() - t0
    print(f"  V15 found {len(cands)} cand(s) in {dt_run:.0f}s")
    ok = False
    for c in cands[:5]:
        pos_err = math.hypot(c.x0 - x_start, c.y0 - y_start)
        v_err = math.hypot(c.vx_px_hr - vx, c.vy_px_hr - vy)
        print(f"   pos=({c.x0:.1f},{c.y0:.1f}) err={pos_err:.1f}px v=({c.vx_px_hr:+.3f},{c.vy_px_hr:+.3f}) "
              f"v_err={v_err:.3f} snr={c.stack_snr:.1f} {c.note}")
        if pos_err < 4.0 and v_err < 3.0 / (span * 24.0) * 1.5:
            ok = True
    # V14 กริดเดิม
    old = build_velocity_grid(v_min_px_hr=0.08, v_max_px_hr=1.5, v_step_px_hr=0.10, angle_step_deg=15.0)
    old_c = run_multinight_digital_tracking(imgs, mjds, vel_grid=old, stack_snr_thresh=5.5, drop_top=1,
                                            max_empty_in_bounds=1 if len(mjds) >= 5 else 0, edge_margin=16, device="cpu")
    old_hit = any(math.hypot(c.x0 - x_start, c.y0 - y_start) < 4.0 for c in old_c)
    print(f"  V14 grid recovered injected TNO: {old_hit}  | V15 recovered: {ok}")
    return ok, old_hit


if __name__ == "__main__":
    fast = "--fast" in sys.argv
    results = []
    results.append(run_case(90.0, [0.0, 1.0, 2.0, 3.0], 700, "90 AU / 4 nights / 3 d"))
    if not fast:
        results.append(run_case(40.0, [0.0, 0.95, 2.0], 760, "40 AU / 3 nights / 2 d", seed=2))
    assert all(r[0] for r in results), "V15 failed to recover an injected TNO"
    assert not any(r[1] for r in results), "V14 grid unexpectedly recovered (test not discriminating)"
    print("\nPASS: V15 recovers injected TNOs; V14 grid cannot.")
