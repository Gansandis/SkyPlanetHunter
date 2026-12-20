"""
Exoplanet Hunter: NASA TESS Light-Curve Transit Search (BLS)
Detects periodic planetary transits and estimates orbital period & planet-to-star radius ratio.
"""

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np


class ExoplanetHunter:
    def fetch_tess_lightcurve(self, target, sector=None, flatten_window=401):
        """Download and clean NASA TESS light curve for a target star (name, TIC ID, or RA/Dec)."""
        kwargs = {"mission": "TESS", "author": "SPOC"}
        if sector is not None:
            kwargs["sector"] = sector
        sr = lk.search_lightcurve(target, **kwargs)
        if len(sr) == 0:
            # Fallback to any TESS pipeline if SPOC is unavailable
            sr = lk.search_lightcurve(target, mission="TESS")
        if len(sr) == 0:
            raise ValueError(f"No NASA TESS data found for target: {target}")

        lc = sr[0].download().remove_nans().normalize()
        # ปรับกราฟให้เรียบเพื่อตัดความผันผวนจากจุดดับ/การหมุนของดาวฤกษ์ เหลือเฉพาะเงาดาวเคราะห์
        if len(lc) > flatten_window:
            lc = lc.flatten(window_length=flatten_window)
        return lc, sr

    @staticmethod
    def search_transit_bls(lc, min_period=0.5, max_period=15.0, n_periods=5000):
        """Run Box Least Squares (BLS) periodogram to find the strongest periodic transit dip."""
        periods = np.linspace(min_period, max_period, n_periods)
        bls = lc.to_periodogram(method="bls", period=periods, frequency_factor=500)

        period = float(bls.period_at_max_power.value)
        t0 = bls.transit_time_at_max_power
        duration = float(bls.duration_at_max_power.value)
        depth = float(bls.depth_at_max_power.value)
        max_power = float(bls.max_power.value)

        # คำนวณอัตราส่วนรัศมีดาวเคราะห์ต่อดาวฤกษ์แม่: Rp / R* = sqrt(depth)
        rp_over_rstar = float(np.sqrt(max(depth, 0.0)))
        # ประมาณขนาดเทียบโลก (สมมติดาวฤกษ์ขนาดเท่าดวงอาทิตย์: 1 R_sun ≈ 109 R_earth)
        est_r_earth = rp_over_rstar * 109.1

        return {
            "bls": bls,
            "period_days": period,
            "t0": t0,
            "duration_hr": duration * 24.0,
            "duration_hours": duration * 24.0,
            "depth": depth,
            "max_power": max_power,
            "rp_over_rstar": rp_over_rstar,
            "est_r_earth": est_r_earth,
        }

    @staticmethod
    def mask_planet(lc, res):
        """Mask out a detected planet's transits so you can search for a 2nd planet in the same system."""
        mask = res["bls"].get_transit_mask(
            period=res["period_days"],
            transit_time=res["t0"],
            duration=res["duration_hr"] / 24.0,
        )
        return lc[~mask]

    @staticmethod
    def save_transit_plot(lc, res, target_name, out_path="exoplanet_transit.png"):
        """Save a clean dark-mode phase-folded transit light curve."""
        folded = lc.fold(period=res["period_days"], epoch_time=res["t0"])
        phase_hr = folded.time.value * 24.0
        flux = folded.flux.value

        # ซูมรอบจุดที่ดาวเคราะห์ตัดหน้าดาวฤกษ์ (±2.5 เท่าของระยะเวลา Transit)
        win = max(res["duration_hr"] * 2.5, 3.0)
        m = np.abs(phase_hr) <= win
        ph_z, fl_z = phase_hr[m], flux[m]

        # หาค่าเฉลี่ยแบบ Bin เพื่อให้เห็นรูปตัว U ของเงาดาวเคราะห์ชัดเจน
        bins = np.linspace(-win, win, 45)
        bin_x, bin_y = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            in_b = (ph_z >= b0) & (ph_z < b1)
            if np.any(in_b):
                bin_x.append(0.5 * (b0 + b1))
                bin_y.append(np.nanmedian(fl_z[in_b]))

        plt.rcParams.update({"font.family": "sans-serif"})
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        fig.patch.set_facecolor("#06080f")
        ax.set_facecolor("#0b0f1c")
        ax.grid(color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.6)

        ax.scatter(ph_z, fl_z, s=8, color="#64748b", alpha=0.35, label="NASA TESS observations")
        ax.plot(bin_x, bin_y, color="#fde68a", lw=2.4, marker="o", markersize=4, label="Binned transit dip")

        ax.set_xlim(-win, win)
        ax.set_title(
            f"{target_name}  •  Period {res['period_days']:.4f} days  •  Est. {res['est_r_earth']:.1f} Earth radii",
            color="#ffffff", fontsize=13, fontweight="bold", pad=12,
        )
        ax.set_xlabel("Time from transit center (hours)", color="#cbd5e1", fontsize=10)
        ax.set_ylabel("Relative star brightness", color="#cbd5e1", fontsize=10)
        ax.tick_params(colors="#94a3b8")
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["bottom", "left"]:
            ax.spines[sp].set_color("#334155")
        ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

        plt.tight_layout()
        plt.savefig(out_path, dpi=180, facecolor="#06080f")
        plt.close(fig)
        return out_path
