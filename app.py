"""
Sky Planet Hunter — Interactive Gradio Web UI
Connects sky_hunter.py (NEOWISE / DECam + GPU + AI) and exoplanet_hunter.py (NASA TESS).
"""

import os
import sys
import tempfile

import gradio as gr
import numpy as np
from astropy.time import Time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from exoplanet_hunter import ExoplanetHunter
from sky_hunter import SkyPlanetHunter

# โหลดโมเดลทั้ง 2 กล้องเตรียมไว้ล่วงหน้าบน GPU
NEO_MODEL = os.path.join(BASE_DIR, "rb_model.pt")
DEC_MODEL = os.path.join(BASE_DIR, "rb_model_decam.pt")

hunter_neo = SkyPlanetHunter(model_path=NEO_MODEL if os.path.exists(NEO_MODEL) else None)
hunter_dec = SkyPlanetHunter(model_path=DEC_MODEL if os.path.exists(DEC_MODEL) else None)
exo_hunter = ExoplanetHunter()


def run_exoplanet_hunt(target_name, min_p, max_p, r_star_sun):
    try:
        if not target_name or not target_name.strip():
            return None, "กรุณากรอกชื่อดาวฤกษ์หรือรหัส TIC เช่น `WASP-18` หรือ `L 98-59`"
        lc, sr = exo_hunter.fetch_tess_lightcurve(target_name.strip())
        res = exo_hunter.search_transit_bls(lc, min_period=float(min_p), max_period=float(max_p), n_periods=5000)
        est_r = res["rp_over_rstar"] * float(r_star_sun) * 109.1

        out_path = os.path.join(tempfile.gettempdir(), "gradio_exo_transit.png")
        res_plot = dict(res)
        res_plot["est_r_earth"] = est_r
        exo_hunter.save_transit_plot(lc, res_plot, f"{target_name.strip()} (NASA TESS)", out_path=out_path)

        summary = (
            f"### ผลวิเคราะห์ดาวฤกษ์ `{target_name.strip()}` (NASA TESS)\n"
            f"- **จำนวนจุดวัดแสง:** {len(lc):,} จุด (พบทั้งหมด {len(sr)} Sectors)\n"
            f"- **คาบการโคจร (Period):** `{res['period_days']:.5f}` วัน\n"
            f"- **ระยะเวลาตัดหน้าดาว:** `{res['duration_hr']:.2f}` ชั่วโมง\n"
            f"- **ความลึกแสงตก (Depth):** `{res['depth'] * 100:.3f}%`\n"
            f"- **ขนาดดาวเคราะห์โดยประมาณ:** `~{est_r:.2f}` เท่าของโลก (อ้างอิงรัศมีดาว `{r_star_sun}` เท่าดวงอาทิตย์)"
        )
        return out_path, summary
    except Exception as e:
        return None, f"**เกิดข้อผิดพลาด:** `{e}`"


def run_solar_system_hunt(telescope, ra_deg, dec_deg, max_frames, v_max):
    try:
        is_decam = "DECam" in telescope
        hunter = hunter_dec if is_decam else hunter_neo
        loc_code = "W84" if is_decam else "500"

        if is_decam:
            frames, mjds, wcs, band = hunter.fetch_decam_visit(float(ra_deg), float(dec_deg), max_frames=int(max_frames))
            sensor_label = f"DECam 4m ({band}-band)"
            min_spd = 1.5
        else:
            frames, mjds, wcs = hunter.fetch_neowise_visit(float(ra_deg), float(dec_deg), half_size=128, max_frames=int(max_frames))
            sensor_label = "NASA NEOWISE W1"
            min_spd = 0.4

        if len(frames) < 3:
            return None, f"พบเฟรมที่ซ้อนทับสมบูรณ์น้อยเกินไป ({len(frames)} เฟรม) ลองเปลี่ยนพิกัดหรือเพิ่มจำนวนเฟรมครับ"

        static_sky, diff_clean = hunter.prepare_diff_stack(frames, mask_dilate=5 if is_decam else 4)
        dt_hr = (mjds - mjds[0]) * 24.0
        vmax_f = float(v_max)
        px, py, vel, snr, _ = hunter.shift_and_stack_gpu(
            diff_clean, dt_hr,
            vx_range=(-vmax_f, vmax_f), vy_range=(-vmax_f, vmax_f),
            coarse_steps=25, min_speed=min_spd,
        )
        ai_prob = hunter.score_candidate(diff_clean, dt_hr, px, py, vel)
        coord = wcs.pixel_to_world(px, py)
        known_name, known_v = hunter.check_skybot(coord, mjds[0], radius_deg=0.04, location=loc_code)

        # สร้างภาพ Clean Space Plate แสดงจุดเคลื่อนที่ตามแนวโคจร
        obs_px = [px + vel[0] * t for t in dt_hr]
        obs_py = [py + vel[1] * t for t in dt_hr]
        next_px = (obs_px[-1] + vel[0] * 12.0, obs_py[-1] + vel[1] * 12.0)

        if known_name:
            status_badge = f"KNOWN: **{known_name}** (V = {known_v:.2f} mag)"
            plate_title = f"Asteroid {known_name}"
        elif ai_prob >= 80.0:
            status_badge = "**NEW CANDIDATE!** (ยังไม่พบในฐานข้อมูล SkyBoT)"
            plate_title = "New Moving Candidate"
        else:
            status_badge = "Low AI Confidence (คาดว่าเป็น Noise / Artifact)"
            plate_title = "Low-Confidence Signal"

        out_path = os.path.join(tempfile.gettempdir(), "gradio_space_plate.png")
        date_str = Time(mjds[0], format="mjd").iso[:10]
        hunter.save_clean_plate(
            static_sky, diff_clean, obs_px, obs_py, mjds,
            title=plate_title,
            subtitle=f"{sensor_label}  •  {date_str} ({len(frames)} frames)",
            out_path=out_path,
            next_px=next_px,
        )

        summary = (
            f"### ผลสแกนจากกล้อง `{sensor_label}`\n"
            f"- **สถานะ:** {status_badge}\n"
            f"- **AI RealBogusNet Confidence:** `{ai_prob:.2f}%`\n"
            f"- **ความเข้มสัญญาณ (SNR):** `{snr:.1f}` | **จำนวนเฟรมที่ใช้:** `{len(frames)}` เฟรม\n"
            f"- **พิกัดท้องฟ้า:** `RA = {coord.ra.deg:.5f}°`, `Dec = {coord.dec.deg:.5f}°`\n"
            f"- **ความเร็วที่ตรวจพบ:** `vx = {vel[0]:+.2f}`, `vy = {vel[1]:+.2f}` px/hr"
        )
        return out_path, summary
    except Exception as e:
        return None, f"**เกิดข้อผิดพลาด:** `{e}`"


with gr.Blocks(title="Sky Planet Hunter") as demo:
    gr.Markdown("# Sky Planet Hunter\nระบบล่าดาวเคราะห์น้อย ดาวเคราะห์แคระ และดาวเคราะห์นอกระบบด้วย GPU + AI")

    with gr.Tabs():
        with gr.Tab("Exoplanet Hunter (NASA TESS)"):
            with gr.Row():
                with gr.Column(scale=1):
                    star_in = gr.Textbox(label="ชื่อดาวฤกษ์ หรือ TIC ID", value="WASP-18")
                    min_p_in = gr.Slider(0.3, 5.0, value=0.5, step=0.1, label="คาบโคจรต่ำสุด (วัน)")
                    max_p_in = gr.Slider(2.0, 20.0, value=10.0, step=0.5, label="คาบโคจรสูงสุด (วัน)")
                    rstar_in = gr.Number(value=1.0, label="รัศมีดาวฤกษ์แม่ (เท่าของดวงอาทิตย์)")
                    exo_btn = gr.Button("Hunt Exoplanet", variant="primary")
                    gr.Examples(
                        examples=[["WASP-18", 0.5, 5.0, 1.0], ["L 98-59", 1.5, 10.0, 0.31], ["Pi Mensae", 1.0, 10.0, 1.1]],
                        inputs=[star_in, min_p_in, max_p_in, rstar_in],
                    )
                with gr.Column(scale=2):
                    exo_img = gr.Image(label="Phase-Folded Transit Light Curve")
                    exo_out = gr.Markdown()
            exo_btn.click(run_exoplanet_hunt, [star_in, min_p_in, max_p_in, rstar_in], [exo_img, exo_out])

        with gr.Tab("Solar System Hunter (NEOWISE / DECam)"):
            with gr.Row():
                with gr.Column(scale=1):
                    tel_in = gr.Radio(["NEOWISE (Fast ~25s)", "DECam 4m (Deep ~60s)"], value="NEOWISE (Fast ~25s)", label="เลือกกล้องโทรทรรศน์")
                    ra_in = gr.Number(value=150.0, label="Right Ascension (RA, deg)")
                    dec_in = gr.Number(value=2.0, label="Declination (Dec, deg)")
                    nf_in = gr.Slider(4, 10, value=6, step=1, label="จำนวนเฟรมสูงสุด")
                    vmax_in = gr.Slider(5, 25, value=10, step=1, label="ช่วงความเร็วสูงสุด (±px/hr)")
                    ss_btn = gr.Button("Hunt Moving Object", variant="primary")
                with gr.Column(scale=2):
                    ss_img = gr.Image(label="Real Space Telescope Plate")
                    ss_out = gr.Markdown()
            ss_btn.click(run_solar_system_hunt, [tel_in, ra_in, dec_in, nf_in, vmax_in], [ss_img, ss_out])

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
