import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.imcce import Skybot
from scipy.ndimage import maximum_filter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sky_hunter import SkyPlanetHunter, normalize_2ch
from mpc_reporter import build_mpc_report


def query_skybot_field(ra_deg: float, dec_deg: float, mjd_mid: float, radius_arcmin: float = 15.0):
    """ดึงรายชื่อดาวเคราะห์น้อยที่รู้จักแล้วในบริเวณที่สแกนจาก IMCCE SkyBoT"""
    try:
        center = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        from astropy.time import Time
        epoch = Time(mjd_mid, format="mjd", scale="utc")
        table = Skybot.cone_search(center, radius_arcmin * u.arcmin, epoch)
        known = []
        for row in table:
            known.append({
                "name": str(row["Name"]),
                "ra": float(row["RA"].to_value(u.deg)),
                "dec": float(row["DEC"].to_value(u.deg)),
                "mv": float(row["V"]) if ("V" in table.colnames and np.isfinite(row["V"])) else None,
            })
        return known
    except Exception as e:
        print(f'คำเตือน SkyBoT: {e}')
        return []


def match_known_object(ra_deg: float, dec_deg: float, known_list: list, max_sep_arcsec: float = 25.0):
    """เทียบพิกัดที่ตรวจพบกับรายการ SkyBoT (เผื่อระยะ parallax ระหว่าง geocentric กับ W84)"""
    if not known_list:
        return None
    det_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    best_match = None
    best_sep = max_sep_arcsec
    for k in known_list:
        k_coord = SkyCoord(ra=k["ra"] * u.deg, dec=k["dec"] * u.deg, frame="icrs")
        sep = det_coord.separation(k_coord).arcsec
        if sep < best_sep:
            best_sep = sep
            best_match = {**k, "sep_arcsec": sep}
    return best_match


def gpu_tile_shift_stack(frames_t: torch.Tensor, dt_hr: torch.Tensor, v_max: float = 120.0, v_step: float = 2.0):
    """สแกน Shift-and-Stack แบบ 2 ขั้น (หยาบ -> ละเอียด) บน PyTorch GPU"""
    N, H, W = frames_t.shape
    device = frames_t.device

    # Noise พื้นฐานก่อน Shift เพื่อป้องกันการหารด้วยศูนย์ตรงขอบ zero-padding
    valid_vals = frames_t[torch.isfinite(frames_t)]
    base_noise = float(torch.std(valid_vals)) if valid_vals.numel() > 0 else 1.0
    norm_factor = max(base_noise / np.sqrt(N), 1e-6)

    # ลบและมาสก์ดาวฤกษ์/กาแล็กซีที่อยู่นิ่ง (static_med > 4 sigma) ทิ้งก่อน Shift-and-Stack
    margin = 20
    static_med = torch.median(frames_t, dim=0).values
    star_mask = (static_med > 4.0 * base_noise).float().unsqueeze(0).unsqueeze(0)
    # ขยายมาสก์รอบดาวสว่าง 5 พิกเซล (11x11)
    star_mask = torch.nn.functional.max_pool2d(star_mask, kernel_size=11, stride=1, padding=5).squeeze(0).squeeze(0) > 0
    frames_t = frames_t.masked_fill(star_mask.unsqueeze(0), 0.0)
    static_med = torch.median(frames_t, dim=0).values

    baseline_hr = float(dt_hr[-1]) if float(dt_hr[-1]) > 0 else 1.0
    min_speed = 8.0 / baseline_hr  # ต้องขยับรวมอย่างน้อย 8 พิกเซลตลอดคืน

    vx_grid = torch.arange(-v_max, v_max + 1e-5, v_step, device=device)
    vy_grid = torch.arange(-v_max, v_max + 1e-5, v_step, device=device)
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing="ij",
    )

    best_snr = -1.0
    best_vx, best_vy = 0.0, 0.0
    best_med = None
    best_mean = None

    for vx in vx_grid:
        for vy in vy_grid:
            if float(torch.hypot(vx, vy)) < min_speed:
                continue
            dx = (vx * dt_hr).view(N, 1, 1) * (2.0 / (W - 1))
            dy = (vy * dt_hr).view(N, 1, 1) * (2.0 / (H - 1))
            grid = torch.stack([xx.unsqueeze(0) + dx, yy.unsqueeze(0) + dy], dim=-1)
            shifted = torch.nn.functional.grid_sample(
                frames_t.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True
            ).squeeze(1)
            med = torch.median(shifted, dim=0).values
            core = med[margin:-margin, margin:-margin]
            peak_val = float(torch.max(core))
            snr = peak_val / norm_factor
            if snr > best_snr:
                # ตรวจเทียบกับภาพอยู่นิ่งตรงตำแหน่งเดียวกัน (ใช้ max ใกล้เคียง +/-3 px)
                cy_c, cx_c = np.unravel_index(int(torch.argmax(core).item()), core.shape)
                cy_f, cx_f = cy_c + margin, cx_c + margin
                s_patch = static_med[max(0, cy_f-3):cy_f+4, max(0, cx_f-3):cx_f+4]
                static_snr = float(torch.max(s_patch)) / norm_factor
                if snr > max(1.25 * static_snr, static_snr + 2.0):
                    best_snr = snr
                    best_vx = float(vx)
                    best_vy = float(vy)
                    best_med = med
                    best_mean = torch.mean(shifted, dim=0)

    return best_snr, best_vx, best_vy, best_med, best_mean


def save_candidate_plate(single_tile, stack_tile, title, out_path, ra_deg=None, dec_deg=None):
    """วาดภาพเปรียบเทียบ 3 ช่อง: Single Frame | Shift-and-Stack | Legacy Survey DR10"""
    import io, requests
    from PIL import Image as PILImage

    ls_img = None
    if ra_deg is not None and dec_deg is not None:
        try:
            ls_url = f"https://www.legacysurvey.org/viewer/jpeg-cutout?ra={ra_deg}&dec={dec_deg}&size=120&layer=ls-dr10&pixscale=0.262"
            r = requests.get(ls_url, timeout=15)
            if r.ok:
                ls_img = PILImage.open(io.BytesIO(r.content))
        except Exception:
            ls_img = None

    ncols = 3 if ls_img is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5), facecolor="#060913")
    for ax, img, subtitle in zip(
        axes[:2],
        [single_tile, stack_tile],
        ["Single DECam Frame (Noise)", "GPU Shift-and-Stack (Recovered)"],
    ):
        ax.set_facecolor("#060913")
        vmin, vmax = np.nanpercentile(img, [10, 99.5])
        ax.imshow(img, cmap="inferno", origin="lower", vmin=vmin, vmax=vmax)
        ax.set_title(subtitle, color="#e2e8f0", fontsize=11, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])

    if ls_img is not None:
        axes[2].imshow(ls_img)
        axes[2].scatter([60], [60], s=200, facecolors="none", edgecolors="#38bdf8", linewidths=1.5)
        axes[2].set_title("Legacy Survey DR10 (Ref)", color="#38bdf8", fontsize=11, pad=8)
        axes[2].set_xticks([])
        axes[2].set_yticks([])

    fig.suptitle(title, color="#ffffff", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="#060913", bbox_inches="tight")
    plt.close(fig)


def run_blind_hunt(
    ra_deg: float = 150.119,
    dec_deg: float = 2.206,
    max_frames: int = 6,
    v_max: float = 115.0,
    snr_thresh: float = 7.0,
    ai_thresh: float = 0.70,
    out_dir: str = None,
):
    if out_dir is None:
        out_dir = os.path.join(BASE_DIR, "hunt_results")
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(BASE_DIR, "rb_model_decam.pt")
    hunter = SkyPlanetHunter(model_path=model_path)

    print(f"กำลังดึงภาพ DECam 4m ที่พิกัด RA={ra_deg}, Dec={dec_deg} ...")
    frames, mjds, wcs, band = hunter.fetch_decam_visit(ra_deg, dec_deg, half_size=512, max_frames=max_frames)
    if frames is None or len(frames) < 4:
        print("ไม่พบชุดเฟรม DECam ที่ซ้อนทับเพียงพอในพิกัดนี้")
        return []

    N, H, W = frames.shape
    from scipy.ndimage import binary_dilation
    static_med = np.nanmedian(frames, axis=0)
    bg_med = float(np.nanmedian(static_med))
    bg_mad = float(np.nanmedian(np.abs(static_med - bg_med))) * 1.4826 + 1e-6
    static_mask = binary_dilation((static_med - bg_med) > (3.5 * bg_mad), iterations=3)
    diff_frames = np.nan_to_num(frames - static_med[None, :, :], nan=0.0)
    diff_frames[:, static_mask] = 0.0
    seen_coords = []
    dt_hr = torch.tensor((mjds - mjds[0]) * 24.0, dtype=torch.float32, device=hunter.device)
    print(f"โหลดสำเร็จ {N} เฟรม (ขนาด {W}x{H}, band={band}) | ช่วงเวลา {dt_hr[-1]:.2f} ชม.")

    # ดึงรายชื่อดาวเคราะห์น้อยที่รู้จักแล้วในสนามจาก SkyBoT
    mjd_mid = float(np.mean(mjds))
    known_list = query_skybot_field(ra_deg, dec_deg, mjd_mid, radius_arcmin=15.0)
    print(f"ฐานข้อมูล SkyBoT พบวัตถุที่รู้จักแล้วในบริเวณนี้: {len(known_list)} ดวง")

    # แบ่งสแกนเป็นไทล์ 256x256 (step 200) เพื่อครอบคลุมทั้ง CCD
    tile_size = 256
    step = 200
    candidates = []
    unk_idx = 1
    known_idx = 1

    print("กำลังรัน GPU Blind Shift-and-Stack + RealBogusNet ...")
    for y0 in range(0, max(1, H - tile_size + 1), 128):
        for x0 in range(0, max(1, W - tile_size + 1), 128):
            tile = diff_frames[:, y0:y0 + tile_size, x0:x0 + tile_size]
            tile_t = torch.tensor(tile, dtype=torch.float32, device=hunter.device)

            snr, vx, vy, med_t, mean_t = gpu_tile_shift_stack(tile_t, dt_hr, v_max=v_max, v_step=4.0)
            if snr < snr_thresh:
                continue

            # หาพิกัดจุดสว่างสุดในโซนกลางไทล์
            med_np = med_t.detach().cpu().numpy()
            mean_np = mean_t.detach().cpu().numpy()
            margin = 36
            cy_loc, cx_loc = np.unravel_index(
                np.argmax(med_np[margin:-margin, margin:-margin]),
                (tile_size - 2 * margin, tile_size - 2 * margin),
            )
            cy_loc += margin
            cx_loc += margin

            # ตัด patch 25x25 ส่งให้ RealBogusNet ตัดสิน
            if cy_loc < 13 or cy_loc > tile_size - 13 or cx_loc < 13 or cx_loc > tile_size - 13:
                continue
            p_med = med_np[cy_loc - 12:cy_loc + 13, cx_loc - 12:cx_loc + 13]
            p_mean = mean_np[cy_loc - 12:cy_loc + 13, cx_loc - 12:cx_loc + 13]
            if (vx * vx + vy * vy) ** 0.5 < 6.0:
                continue
            if float(np.mean(np.abs(p_med) < 1e-7)) > 0.15:
                continue

            # Normalize patch ให้ตรงกับตอนเทรน RealBogusNet
            inp = torch.tensor(normalize_2ch(p_med, p_mean)[None, ...], dtype=torch.float32, device=hunter.device)

            with torch.no_grad():
                prob = float(torch.sigmoid(hunter.model(inp)).item())

            if prob < ai_thresh:
                continue

            # แปลงพิกัดพิกเซลเต็มเฟรม -> พิกัดท้องฟ้า (RA, Dec) ในแต่ละเฟรม
            gx0 = x0 + cx_loc
            gy0 = y0 + cy_loc
            ras, decs = [], []
            for dt in dt_hr.cpu().numpy():
                px = gx0 + vx * dt
                py = gy0 + vy * dt
                sky = wcs.pixel_to_world(px, py)
                ras.append(float(sky.ra.deg))
                decs.append(float(sky.dec.deg))

            if any(abs(ras[0] - r0) < 0.003 and abs(decs[0] - d0) < 0.003 for r0, d0 in seen_coords):
                continue
            seen_coords.append((ras[0], decs[0]))
            match = match_known_object(ras[0], decs[0], known_list, max_sep_arcsec=25.0)
            known_name = match["name"] if match else None
            status = f"KNOWN ({known_name})" if known_name else "UNKNOWN CANDIDATE"
            if not known_name:
                desig = f"SPH{unk_idx:03d}"
                unk_idx += 1
            else:
                desig = f"K{known_idx:04d}"
                known_idx += 1

            plate_path = os.path.join(out_dir, f"{desig}_plate.png")
            single_crop = tile[0, cy_loc - 30:cy_loc + 30, cx_loc - 30:cx_loc + 30]
            stack_crop = med_np[cy_loc - 30:cy_loc + 30, cx_loc - 30:cx_loc + 30]
            save_candidate_plate(
                single_crop,
                stack_crop,
                f"{status} | SNR={snr:.1f} | AI={prob*100:.1f}% | v=({vx:+.1f}, {vy:+.1f}) px/hr",
                plate_path,
                ra_deg=ras[0],
                dec_deg=decs[0],
            )

            cand = {
                "desig": desig,
                "status": status,
                "known_name": known_name,
                "ra": ras[0],
                "dec": decs[0],
                "snr": snr,
                "ai_prob": prob,
                "vx": vx,
                "vy": vy,
                "mjds": mjds.tolist(),
                "ras": ras,
                "decs": decs,
                "band": band,
                "plate_path": plate_path,
                "vet_image": plate_path,
            }
            candidates.append(cand)
            print(f"  [พบวัตถุ] {status} | RA={ras[0]:.5f}, Dec={decs[0]:.5f} | SNR={snr:.1f} | AI={prob*100:.1f}%")

    # ออกรายงาน IAU MPC 80-Column
    if candidates:
        report_txt = build_mpc_report(candidates, obs_code="W84")
        report_path = os.path.join(out_dir, "mpc_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_txt)
        print(f"\nสร้างรายงานมาตรฐาน IAU MPC 80-Column เรียบร้อย: {report_path}")
        print("--- ตัวอย่างรายงาน MPC ---")
        print(report_txt)
    else:
        print("\nไม่พบวัตถุที่ผ่านเกณฑ์ AI ในรอบสแกนนี้")

    return candidates


if __name__ == "__main__":
    run_blind_hunt(ra_deg=150.119, dec_deg=2.206, max_frames=6, v_max=115.0)
