import os
import sys
import time
import traceback
import numpy as np
import torch
import matplotlib.pyplot as plt
import gradio as gr
from astropy.time import Time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from sky_hunter import SkyPlanetHunter
from exoplanet_hunter import ExoplanetHunter


# ==========================================
# TAB 1: SOLAR SYSTEM MOVING OBJECT HUNTER
# ==========================================
def hunt_solar_system(telescope, ra_deg, dec_deg, max_frames, v_max):
    try:
        is_decam = "DECam" in telescope
        model_file = "rb_model_decam.pt" if is_decam else "rb_model.pt"
        model_path = os.path.join(BASE_DIR, model_file)

        hunter = SkyPlanetHunter(model_path=model_path)
        if is_decam:
            frames, mjds, wcs, band = hunter.fetch_decam_visit(
                float(ra_deg), float(dec_deg), max_frames=int(max_frames)
            )
            cam_label = f"DECam 4m ({band}-band)"
        else:
            frames, mjds, wcs = hunter.fetch_neowise_visit(
                float(ra_deg), float(dec_deg), max_frames=int(max_frames)
            )
            cam_label = "NASA NEOWISE W1"

        if frames is None or len(frames) < 3:
            n_got = 0 if frames is None else len(frames)
            return None, f"พบเฟรมที่ซ้อนทับสมบูรณ์น้อยเกินไป ({n_got} เฟรม) ลองเปลี่ยนพิกัดหรือเพิ่มจำนวนเฟรมครับ"

        N, H, W = frames.shape
        dt_hr = torch.tensor((mjds - mjds[0]) * 24.0, dtype=torch.float32, device=hunter.device)

        # ลบภาพนิ่ง (Static Sky Subtraction) + มาสก์ดาวสว่าง
        static_sky = np.nanmedian(frames, axis=0)
        diff = np.nan_to_num(frames - static_sky, nan=0.0)
        frames_t = torch.tensor(diff, dtype=torch.float32, device=hunter.device)

        valid = frames_t[torch.isfinite(frames_t)]
        base_noise = float(torch.std(valid)) if valid.numel() > 0 else 1.0
        norm_factor = max(base_noise / np.sqrt(N), 1e-6)

        v_lim = float(v_max)
        v_step = max(1.0, v_lim / 12.0)
        vx_grid = torch.arange(-v_lim, v_lim + 1e-5, v_step, device=hunter.device)
        vy_grid = torch.arange(-v_lim, v_lim + 1e-5, v_step, device=hunter.device)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=hunter.device),
            torch.linspace(-1, 1, W, device=hunter.device),
            indexing="ij",
        )

        best_snr, best_vx, best_vy = -1.0, 0.0, 0.0
        best_med, best_mean = None, None
        baseline_hr = float(dt_hr[-1]) if float(dt_hr[-1]) > 0 else 1.0
        min_speed = 4.0 / baseline_hr
        margin = 20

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
                snr = float(torch.max(core)) / norm_factor
                if snr > best_snr:
                    best_snr, best_vx, best_vy = snr, float(vx), float(vy)
                    best_med = med
                    best_mean = torch.mean(shifted, dim=0)

        if best_med is None:
            return None, "ไม่พบสัญญาณที่เคลื่อนที่เกินเกณฑ์ในบริเวณนี้ครับ"

        med_np = best_med.detach().cpu().numpy()
        mean_np = best_mean.detach().cpu().numpy()
        cy, cx = np.unravel_index(np.argmax(med_np[margin:-margin, margin:-margin]), (H - 2 * margin, W - 2 * margin))
        cy += margin
        cx += margin

        prob = 0.0
        if 13 <= cy <= H - 13 and 13 <= cx <= W - 13:
            pm = med_np[cy - 12:cy + 13, cx - 12:cx + 13]
            pn = mean_np[cy - 12:cy + 13, cx - 12:cx + 13]
            pm = (pm - np.mean(pm)) / (np.std(pm) + 1e-6)
            pn = (pn - np.mean(pn)) / (np.std(pn) + 1e-6)
            inp = torch.tensor(np.stack([pm, pn])[None, ...], dtype=torch.float32, device=hunter.device)
            with torch.no_grad():
                prob = float(torch.sigmoid(hunter.model(inp)).item())

        sky = wcs.pixel_to_world(cx, cy)
        t_start = Time(mjds[0], format="mjd").iso[:10]

        fig, ax = plt.subplots(figsize=(7, 5.5), facecolor="#060913")
        ax.set_facecolor("#060913")
        vmin, vmax = np.nanpercentile(med_np, [15, 99.6])
        if vmin >= vmax:
            vmax = vmin + 1e-3
        ax.imshow(med_np, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        ax.scatter([cx], [cy], s=220, facecolors="none", edgecolors="#facc15", linewidths=1.8)
        ax.set_title(f"{cam_label}  |  {t_start} ({N} frames)", color="#f8fafc", fontsize=11, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        plate_path = f"/tmp/solar_plate_{int(time.time()*1000)}.png"
        plt.savefig(plate_path, dpi=140, facecolor="#060913", bbox_inches="tight")
        plt.close(fig)

        status = "REAL MOVING OBJECT" if prob >= 0.70 else "Low AI Confidence (คาดว่าเป็น Noise / Artifact)"
        summary = f"""### ผลสแกนจากกล้อง `{cam_label}`
- **สถานะ:** {status}
- **AI RealBogusNet Confidence:** `{prob * 100:.2f}%`
- **ความเข้มสัญญาณ (SNR):** `{best_snr:.1f}` | **จำนวนเฟรมที่ใช้:** `{N}` เฟรม
- **พิกัดท้องฟ้า:** `RA = {sky.ra.deg:.5f}°`, `Dec = {sky.dec.deg:.5f}°`
- **ความเร็วที่ตรวจพบ:** `vx = {best_vx:+.2f}`, `vy = {best_vy:+.2f}` px/hr
"""
        return plate_path, summary
    except Exception:
        return None, f"เกิดข้อผิดพลาด:\n```\n{traceback.format_exc()}\n```"


# ==========================================
# TAB 2: EXOPLANET & HABITABLE ZONE HUNTER
# ==========================================
def estimate_hz_status(period_days, r_star_sun, t_star_k):
    m_star = max(0.08, float(r_star_sun) ** 1.25)
    p_yr = float(period_days) / 365.25
    a_au = (m_star * (p_yr ** 2)) ** (1.0 / 3.0)
    r_au = float(r_star_sun) * 0.00465047

    teq_k = float(t_star_k) * np.sqrt(r_au / (2.0 * a_au)) * ((1.0 - 0.3) ** 0.25)
    teq_c = teq_k - 273.15

    if 180.0 <= teq_k <= 310.0:
        hz = "Habitable Zone (Temperate)"
    elif teq_k > 310.0:
        hz = "Too Hot (Inner Zone)"
    else:
        hz = "Too Cold (Outer Zone)"
    return a_au, teq_k, teq_c, hz


def hunt_exoplanet_ui(star_name, min_p, max_p, max_planets, r_star, t_star):
    try:
        eh = ExoplanetHunter()
        fetched = eh.fetch_tess_lightcurve(star_name.strip())
        if isinstance(fetched, tuple):
            lc = fetched[0]
            n_sec = len(fetched[1]) if (len(fetched) > 1 and hasattr(fetched[1], "__len__")) else (fetched[1] if len(fetched) > 1 else 0); meta_info = f" (พบข้อมูล {n_sec} Sectors)" if n_sec else ""
        else:
            lc = fetched
            meta_info = ""

        if lc is None or len(lc) < 50:
            return None, f"ไม่พบข้อมูลกราฟแสง NASA TESS สำหรับ `{star_name}` ครับ"

        n_planets = int(max_planets)
        work_lc = lc
        results = []
        colors = ["#facc15", "#38bdf8", "#c084fc"]

        fig, axes = plt.subplots(1, n_planets, figsize=(5.5 * n_planets, 4.5), facecolor="#060913", squeeze=False)
        axes = axes[0]

        for idx in range(n_planets):
            res = eh.search_transit_bls(work_lc, min_period=float(min_p), max_period=float(max_p))
            p = float(res.get("period_days", res.get("period")))
            t0 = res.get("t0", res.get("transit_time", res.get("t0_btjd", 0.0)))
            if "duration_hours" in res:
                dur_hr = float(res["duration_hours"])
            elif "duration_hr" in res:
                dur_hr = float(res["duration_hr"])
            elif "duration_days" in res:
                dur_hr = float(res["duration_days"]) * 24.0
            else:
                dur_hr = float(res.get("duration", 0.05)) * 24.0

            if "depth" in res:
                depth = float(res["depth"])
            elif "depth_pct" in res:
                depth = float(res["depth_pct"]) / 100.0
            else:
                depth = 0.0

            r_earth = np.sqrt(max(depth, 0.0)) * float(r_star) * 109.076
            a_au, teq_k, teq_c, hz = estimate_hz_status(p, r_star, t_star)
            results.append({
                "idx": idx + 1, "period": p, "dur_hr": dur_hr,
                "depth_pct": depth * 100.0, "r_earth": r_earth,
                "a_au": a_au, "teq_k": teq_k, "teq_c": teq_c, "hz": hz,
            })

            folded = work_lc.fold(period=p, epoch_time=t0)
            phase_hr = folded.time.value * 24.0
            flux = folded.flux.value
            win = max(3.0, dur_hr * 2.5)
            mask_win = np.abs(phase_hr) <= win

            ax = axes[idx]
            ax.set_facecolor("#0b1120")
            ax.scatter(phase_hr[mask_win], flux[mask_win], s=4, alpha=0.28, color="#94a3b8")

            bins = np.linspace(-win, win, 32)
            bx, by = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                sel = (phase_hr >= b0) & (phase_hr < b1)
                if np.sum(sel) > 3:
                    bx.append(0.5 * (b0 + b1))
                    by.append(np.nanmedian(flux[sel]))
            ax.plot(bx, by, "-o", markersize=3, linewidth=2.0, color=colors[idx % len(colors)])
            ax.set_title(f"Planet #{idx+1} • P={p:.4f} d\n{r_earth:.2f} R_earth | Teq={teq_k:.0f} K", color="#f8fafc", fontsize=10.5)
            ax.set_xlabel("Time from transit center (hr)", color="#cbd5e1", fontsize=9)
            if idx == 0:
                ax.set_ylabel("Relative star brightness", color="#cbd5e1", fontsize=9)
            ax.tick_params(colors="#94a3b8")
            ax.grid(alpha=0.15, color="#475569")

            if idx < n_planets - 1:
                work_lc = ExoplanetHunter.mask_planet(work_lc, res)

        fig.suptitle(f"NASA TESS Transit Discovery: {star_name}", color="#ffffff", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        out_img = f"/tmp/exoplanet_plate_{int(time.time()*1000)}.png"
        plt.savefig(out_img, dpi=140, facecolor="#060913", bbox_inches="tight")
        plt.close(fig)

        lines = [f"### ผลวิเคราะห์ดาวฤกษ์ `{star_name}` (NASA TESS){meta_info}", f"- **จำนวนจุดวัดแสง:** `{len(lc):,}` จุด | **ดาวแม่:** `R = {r_star} R_sun`, `T = {t_star} K`", ""]
        for r in results:
            lines.append(
                f"- **Planet #{r['idx']}:** Period `{r['period']:.4f}` วัน | Depth `{r['depth_pct']:.3f}%` | ขนาด `~{r['r_earth']:.2f} R_earth` | "
                f"วงโคจร `{r['a_au']:.3f} AU` | อุณหภูมิสมดุล `{r['teq_k']:.0f} K` (`{r['teq_c']:+.0f}°C`) → **{r['hz']}**"
            )
        return out_img, "\n".join(lines)
    except Exception:
        return None, f"เกิดข้อผิดพลาด:\n```\n{traceback.format_exc()}\n```"


with gr.Blocks(theme=gr.themes.Soft(primary_hue="orange", neutral_hue="slate"), title="Sky Planet Hunter") as demo:
    gr.Markdown("# 🪐 Sky Planet Hunter\n**ระบบ AI ล่าดาวเคราะห์น้อย (NEOWISE / DECam) และดาวเคราะห์นอกระบบสุริยะ (NASA TESS)**")

    with gr.Tabs():
        with gr.Tab("☄️ Solar System Hunter (NEOWISE / DECam)"):
            with gr.Row():
                with gr.Column(scale=1):
                    tel = gr.Radio(["NEOWISE (Fast ~25s)", "DECam 4m (Deep ~60s)"], value="NEOWISE (Fast ~25s)", label="เลือกกล้องโทรทรรศน์")
                    ra_in = gr.Number(value=150.0, label="Right Ascension (RA, deg)")
                    dec_in = gr.Number(value=2.0, label="Declination (Dec, deg)")
                    max_fr = gr.Slider(4, 15, value=10, step=1, label="จำนวนเฟรมสูงสุด")
                    vmax_in = gr.Slider(4, 120, value=14, step=2, label="ช่วงความเร็วสูงสุด (±px/hr)")
                    btn_solar = gr.Button("Hunt Moving Object", variant="primary")
                with gr.Column(scale=2):
                    solar_img = gr.Image(label="Real Space Telescope Plate")
                    solar_out = gr.Markdown()
            btn_solar.click(hunt_solar_system, [tel, ra_in, dec_in, max_fr, vmax_in], [solar_img, solar_out])

        with gr.Tab("🌍 Exoplanet & Habitable Zone (NASA TESS)"):
            with gr.Row():
                with gr.Column(scale=1):
                    star_in = gr.Textbox(value="L 98-59", label="ชื่อดาวฤกษ์ หรือ TIC ID")
                    min_p = gr.Slider(0.3, 5.0, value=1.5, step=0.1, label="คาบโคจรต่ำสุด (วัน)")
                    max_p = gr.Slider(2.0, 30.0, value=10.0, step=0.5, label="คาบโคจรสูงสุด (วัน)")
                    n_pl = gr.Slider(1, 3, value=3, step=1, label="จำนวนดาวเคราะห์สูงสุดที่สแกนหา")
                    r_star = gr.Number(value=0.31, label="รัศมีดาวฤกษ์แม่ (เท่าของดวงอาทิตย์)")
                    t_star = gr.Number(value=3415, label="อุณหภูมิผิวดาวฤกษ์แม่ (K)")
                    btn_exo = gr.Button("Hunt Exoplanet", variant="primary")
                    gr.Examples(
                        examples=[
                            ["WASP-18", 0.5, 5.0, 1, 1.22, 6400],
                            ["L 98-59", 1.5, 10.0, 3, 0.31, 3415],
                            ["TOI-700", 5.0, 20.0, 2, 0.42, 3480],
                            ["Pi Mensae", 1.0, 10.0, 1, 1.10, 6037],
                        ],
                        inputs=[star_in, min_p, max_p, n_pl, r_star, t_star],
                    )
                with gr.Column(scale=2):
                    exo_img = gr.Image(label="Phase-Folded Transit Light Curve")
                    exo_out = gr.Markdown()
            btn_exo.click(hunt_exoplanet_ui, [star_in, min_p, max_p, n_pl, r_star, t_star], [exo_img, exo_out])

demo.launch(share=not bool(os.getenv("SPACE_ID")))
