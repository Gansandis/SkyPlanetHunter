"""
Sky Planet Hunter: GPU Shift-and-Stack + Real/Bogus CNN + 2-Body Orbit Fitting
Supports NASA NEOWISE (IRSA) and DECam (NOIRLab) free archival FITS imagery.
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import sep
import torch
import torch.nn as nn
import torch.nn.functional as F
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import ImageNormalize, PowerStretch
from astropy.wcs import WCS
from astroquery.imcce import Skybot
from astroquery.ipac.irsa import Irsa
from reproject import reproject_interp
from scipy.integrate import solve_ivp
from scipy.ndimage import binary_dilation
from scipy.optimize import least_squares

MU_SUN = 0.00029591220828559104  # AU^3 / day^2
PATCH_R = 12


class RealBogusNet(nn.Module):
    """2-channel (Median + Mean stack) CNN for separating real moving objects from artifacts."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def normalize_2ch(med_patch, mean_patch):
    stack2 = np.stack([med_patch, mean_patch], axis=0).astype(np.float32)
    scale = np.std(stack2) + 1e-5
    return np.clip((stack2 - np.median(stack2)) / scale, -5.0, 20.0)


class SkyPlanetHunter:
    def __init__(self, model_path=None, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RealBogusNet().to(self.device)
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()

    def fetch_neowise_visit(self, ra_deg, dec_deg, radius_deg=0.05, half_size=128, max_frames=12):
        pos = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        results = Irsa.query_sia(pos=(pos, radius_deg * u.deg), collection="neowiser")

        w1_rows, seen = [], set()
        for r in results:
            url = str(r["access_url"])
            band = str(r["energy_bandpassname"]) if "energy_bandpassname" in results.colnames else "W1"
            t_val = round(float(r["t_min"]), 5)
            if url.endswith(".fits") and "int" in url and "W1" in band and t_val not in seen:
                w1_rows.append(r)
                seen.add(t_val)
        w1_rows.sort(key=lambda r: float(r["t_min"]))

        clusters = []
        for r in w1_rows:
            t = float(r["t_min"])
            if not clusters or (t - float(clusters[-1][-1]["t_min"])) > 3.0:
                clusters.append([r])
            else:
                clusters[-1].append(r)
        if not clusters:
            return None, None, None
        visit = max(clusters, key=len)[:max_frames]

        with fits.open(visit[0]["access_url"]) as ref_hdul:
            ref_data = ref_hdul[0].data.astype(np.float32)
            ref_wcs = WCS(ref_hdul[0].header)
        px_c, py_c = ref_wcs.world_to_pixel(pos)
        cx = int(np.clip(round(float(px_c)), half_size, ref_data.shape[1] - half_size))
        cy = int(np.clip(round(float(py_c)), half_size, ref_data.shape[0] - half_size))

        aligned, mjds = [], []
        for r in visit:
            with fits.open(r["access_url"]) as hdul:
                img = hdul[0].data.astype(np.float32)
                wcs = WCS(hdul[0].header)
                reproj, _ = reproject_interp((img, wcs), ref_wcs, shape_out=ref_data.shape)
                crop = reproj[cy - half_size:cy + half_size, cx - half_size:cx + half_size]
                if np.isnan(crop).mean() > 0.50:
                    continue
                crop = np.nan_to_num(crop, nan=float(np.nanmedian(crop)))
                bkg = sep.Background(np.ascontiguousarray(crop, dtype=np.float64))
                aligned.append(crop - bkg.back())
                mjds.append(float(r["t_min"]))

        sub_wcs = ref_wcs[cy - half_size:cy + half_size, cx - half_size:cx + half_size]
        return np.array(aligned, dtype=np.float32), np.array(mjds, dtype=np.float64), sub_wcs

    def fetch_decam_visit(self, ra_deg, dec_deg, bands=("r", "g", "i", "VR"), half_size=256, max_frames=8):
        sia_url = "https://astroarchive.noirlab.edu/api/sia/vohdu"
        params = {
            "POS": f"{ra_deg:.5f},{dec_deg:.5f}", "SIZE": "0.05",
            "instrument": "decam", "proc_type": "instcal", "prod_type": "image", "format": "json",
        }
        resp = requests.get(sia_url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        rows = data if isinstance(data, list) else data.get("results", data.get("data", []))
        df = pd.DataFrame(rows).dropna(subset=["url", "file_dateobs"]).copy()
        if "ra_center" in df.columns and "dec_center" in df.columns:
            df["ra_center"] = pd.to_numeric(df["ra_center"], errors="coerce")
            df["dec_center"] = pd.to_numeric(df["dec_center"], errors="coerce")
            sep_deg = np.hypot((df["ra_center"] - ra_deg) * np.cos(np.deg2rad(dec_deg)), df["dec_center"] - dec_deg)
            df = df[sep_deg <= 0.15].copy()

        df["band"] = df["archive_filename"].apply(
            lambda s: m.group(1) if (m := re.search(r"_ooi_([A-Za-z0-9]+)_", str(s))) else "UNK"
        )
        df = df[df["band"].isin(bands)].copy()
        df["dt_utc"] = pd.to_datetime(df["file_dateobs"], errors="coerce")
        df = df.dropna(subset=["dt_utc"]).sort_values("dt_utc").reset_index(drop=True)
        df["mjd"] = Time(df["dt_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist(), format="isot").mjd
        df["night_id"] = (df["mjd"].diff().fillna(0) > 0.35).cumsum()
        df = df.drop_duplicates(subset=["night_id", "band", "mjd"]).copy()

        summary = df.groupby(["night_id", "band"]).agg(
            n_frames=("url", "count"),
            span_hr=("mjd", lambda s: (s.max() - s.min()) * 24.0),
        ).reset_index()
        good = summary[(summary["n_frames"] >= 5) & (summary["span_hr"] >= 0.5) & (summary["span_hr"] <= 6.0)]
        band_rank = {'VR': 4, 'r': 4, 'i': 3, 'g': 1}
        good = good.copy()
        good['score'] = good['n_frames'] + good['band'].map(lambda b: band_rank.get(b, 0) * 2)
        if good.empty:
            print('ไม่พบชุดเฟรม DECam ที่ซ้อนทับเพียงพอในพิกัดนี้')
            return None, None, None, None
        top = good.sort_values(['score', 'n_frames'], ascending=False).iloc[0]

        visit_df = df[(df["night_id"] == top["night_id"]) & (df["band"] == top["band"])].sort_values("mjd")
        idxs = np.linspace(0, len(visit_df) - 1, min(max_frames, len(visit_df)), dtype=int)
        visit_df = visit_df.iloc[idxs].reset_index(drop=True)

        def _dl(args):
            i, url_i, mjd_i = args
            try:
                r = requests.get(url_i, timeout=120)
                r.raise_for_status()
                with fits.open(io.BytesIO(r.content)) as hdul:
                    hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
                    return i, hdu.data.astype(np.float32), WCS(hdu.header), float(mjd_i)
            except Exception:
                return None

        tasks = [(i, row["url"], row["mjd"]) for i, row in visit_df.iterrows()]
        with ThreadPoolExecutor(max_workers=4) as ex:
            loaded = sorted([x for x in ex.map(_dl, tasks) if x is not None], key=lambda x: x[3])
        if not loaded:
            return None, None, None, None

        ref_img, ref_wcs = loaded[0][1], loaded[0][2]
        pos = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        px_c, py_c = ref_wcs.world_to_pixel(pos)
        cx = int(np.clip(round(float(px_c)), half_size, ref_img.shape[1] - half_size))
        cy = int(np.clip(round(float(py_c)), half_size, ref_img.shape[0] - half_size))
        sub_wcs = ref_wcs[cy - half_size:cy + half_size, cx - half_size:cx + half_size]

        def _align_one(item):
            idx_k, (_, img_i, wcs_i, mjd_i) = item
            if idx_k == 0:
                crop = img_i[cy - half_size:cy + half_size, cx - half_size:cx + half_size]
            else:
                crop, _ = reproject_interp((img_i, wcs_i), sub_wcs, shape_out=(2 * half_size, 2 * half_size))
            if np.isnan(crop).mean() > 0.50:
                return None
            crop = np.nan_to_num(crop, nan=float(np.nanmedian(crop)))
            bkg = sep.Background(np.ascontiguousarray(crop, dtype=np.float64))
            return (crop - bkg.back(), mjd_i)
        with ThreadPoolExecutor(max_workers=4) as ex_al:
            res_al = [x for x in ex_al.map(_align_one, enumerate(loaded)) if x is not None]
        aligned = [x[0] for x in res_al]
        mjds = [x[1] for x in res_al]

        return np.array(aligned, dtype=np.float32), np.array(mjds, dtype=np.float64), sub_wcs, str(top["band"])

    @staticmethod
    def prepare_diff_stack(aligned_frames, star_sigma=5.0, mask_dilate=4):
        static_sky = np.median(aligned_frames, axis=0)
        diff = aligned_frames - static_sky
        sky_std = float(np.median(np.abs(static_sky - np.median(static_sky))) * 1.4826)
        star_mask = binary_dilation(static_sky > (np.median(static_sky) + star_sigma * sky_std), iterations=mask_dilate)
        diff_clean = diff.copy()
        diff_clean[:, star_mask] = 0.0
        return static_sky, diff_clean

    def shift_and_stack_gpu(
        self, diff_frames, dt_hours, vx_range=(-12, 12), vy_range=(-12, 12),
        coarse_steps=31, min_speed=0.4, fine_half=1.2, fine_steps=13, border=20,
    ):
        n_f, h, w = diff_frames.shape
        ft = torch.tensor(diff_frames, device=self.device, dtype=torch.float32)
        dt_t = torch.tensor(dt_hours, device=self.device, dtype=torch.float32)
        by, bx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=self.device),
            torch.linspace(-1, 1, w, device=self.device),
            indexing="ij",
        )
        nz = diff_frames[diff_frames != 0]
        stack_noise = (float(np.median(np.abs(nz - np.median(nz))) * 1.4826) + 1e-5) / np.sqrt(n_f)

        def _grid(vx_vals, vy_vals):
            bs, bst, bv = -1.0, None, (0.0, 0.0)
            for vx in vx_vals:
                for vy in vy_vals:
                    if abs(vx.item()) < min_speed and abs(vy.item()) < min_speed:
                        continue
                    dx = (vx * dt_t) * (2.0 / max(w - 1, 1))
                    dy = (vy * dt_t) * (2.0 / max(h - 1, 1))
                    grid = torch.stack([bx.unsqueeze(0) + dx.view(n_f, 1, 1), by.unsqueeze(0) + dy.view(n_f, 1, 1)], dim=-1)
                    st = F.grid_sample(ft.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(1).median(dim=0).values
                    snr = st[border:-border, border:-border].max().item() / stack_noise
                    if np.isfinite(snr) and snr > bs:
                        bs, bst, bv = snr, st.detach().cpu().numpy(), (vx.item(), vy.item())
            return bs, bst, bv

        _, _, v1 = _grid(
            torch.linspace(vx_range[0], vx_range[1], coarse_steps, device=self.device),
            torch.linspace(vy_range[0], vy_range[1], coarse_steps, device=self.device),
        )
        snr, stack, vel = _grid(
            torch.linspace(v1[0] - fine_half, v1[0] + fine_half, fine_steps, device=self.device),
            torch.linspace(v1[1] - fine_half, v1[1] + fine_half, fine_steps, device=self.device),
        )
        inner = stack[border:-border, border:-border]
        py, px = np.unravel_index(np.argmax(inner), inner.shape)
        return float(px + border), float(py + border), vel, float(snr), stack

    def score_candidate(self, diff_frames, dt_hours, px, py, vel):
        n_f, h, w = diff_frames.shape
        patches = []
        for k in range(n_f):
            xi = int(np.clip(round(px + vel[0] * dt_hours[k]), PATCH_R, w - PATCH_R - 1))
            yi = int(np.clip(round(py + vel[1] * dt_hours[k]), PATCH_R, h - PATCH_R - 1))
            patches.append(diff_frames[k, yi - PATCH_R:yi + PATCH_R + 1, xi - PATCH_R:xi + PATCH_R + 1])
        patches = np.array(patches)
        inp = normalize_2ch(np.median(patches, axis=0), np.mean(patches, axis=0))
        with torch.no_grad():
            return float(torch.sigmoid(self.model(torch.tensor(inp[None, ...], device=self.device))).item() * 100.0)

    @staticmethod
    def check_skybot(coord, mjd, radius_deg=0.03, location="500"):
        try:
            res = Skybot.cone_search(coord, radius_deg * u.deg, Time(mjd, format="mjd"), location=location)
            return str(res["Name"][0]), float(res["V"][0])
        except Exception:
            return None, None

    @staticmethod
    def fit_orbit_2body(obs_ra, obs_dec, obs_mjds, predict_days=(1.0, 3.0, 7.0)):
        obs_times = Time(obs_mjds, format="mjd")
        dt_days = np.array(obs_mjds) - obs_mjds[0]
        ra_rad, dec_rad = np.deg2rad(obs_ra), np.deg2rad(obs_dec)
        u_obs = np.column_stack([np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)])
        earth_h = (get_body_barycentric("earth", obs_times) - get_body_barycentric("sun", obs_times)).xyz.to_value(u.AU).T

        def _ode(t, y):
            r, v = y[:3], y[3:]
            return np.concatenate([v, -MU_SUN * r / (np.linalg.norm(r) ** 3)])

        def _prop(r0, v0, dts):
            y0 = np.concatenate([r0, v0])
            out = np.zeros((len(dts), 3))
            for k, dt in enumerate(dts):
                out[k] = r0 if abs(dt) < 1e-12 else solve_ivp(_ode, [0.0, float(dt)], y0, rtol=1e-10, atol=1e-12).y[:3, -1]
            return out

        def _res(params):
            d0, vx, vy, vz = params
            r0_t = earth_h[0] + d0 * u_obs[0]
            v0_t = np.array([vx, vy, vz])
            pred_rho = _prop(r0_t, v0_t, dt_days) - earth_h
            pred_u = pred_rho / np.linalg.norm(pred_rho, axis=1, keepdims=True)
            v_circ = np.sqrt(MU_SUN / np.linalg.norm(r0_t))
            return np.concatenate([(pred_u - u_obs).ravel() * 206265.0, [(np.linalg.norm(v0_t) - v_circ) * 150.0]])

        v_init = ((earth_h[-1] + 2.0 * u_obs[-1]) - (earth_h[0] + 2.0 * u_obs[0])) / dt_days[-1]
        fit = least_squares(_res, [2.0, *v_init], bounds=([0.2, -0.05, -0.05, -0.05], [100.0, 0.05, 0.05, 0.05]))
        d_fit, vx_f, vy_f, vz_f = fit.x
        r_fit, v_fit = earth_h[0] + d_fit * u_obs[0], np.array([vx_f, vy_f, vz_f])

        f_days = np.array(predict_days, dtype=float)
        f_times = Time(obs_mjds[0] + f_days, format="mjd")
        earth_f = (get_body_barycentric("earth", f_times) - get_body_barycentric("sun", f_times)).xyz.to_value(u.AU).T
        rho_f = _prop(r_fit, v_fit, f_days) - earth_f
        preds = [
            (float(d), float(np.rad2deg(np.arctan2(r[1], r[0])) % 360.0), float(np.rad2deg(np.arcsin(r[2] / np.linalg.norm(r)))))
            for d, r in zip(f_days, rho_f)
        ]
        return r_fit, v_fit, preds

    @staticmethod
    def save_clean_plate(static_sky, diff_frames, obs_px, obs_py, obs_mjds, title, subtitle, out_path="clean_plate.png", next_px=None):
        sky_med = np.median(static_sky)
        sky_mad = np.median(np.abs(static_sky - sky_med)) * 1.4826
        norm_sky = ImageNormalize(static_sky, vmin=sky_med + 1.2 * sky_mad, vmax=np.percentile(static_sky, 99.6), stretch=PowerStretch(0.45))

        yy, xx = np.indices(static_sky.shape)
        glow = np.zeros_like(static_sky)
        for i in range(len(obs_px)):
            m = (xx - obs_px[i]) ** 2 + (yy - obs_py[i]) ** 2 <= 8.0 ** 2
            glow[m] = np.maximum(glow[m], np.clip(diff_frames[i], 0, None)[m])

        glow_rgba = np.zeros((*static_sky.shape, 4))
        g_max = np.percentile(glow[glow > 0], 98) if np.any(glow > 0) else 1.0
        g_norm = np.clip(glow / (g_max + 1e-6), 0, 1) ** 0.65
        glow_rgba[..., 0], glow_rgba[..., 1], glow_rgba[..., 2] = 1.0, 0.82, 0.45
        glow_rgba[..., 3] = np.where(g_norm > 0.12, g_norm * 0.95, 0.0)

        plt.rcParams.update({"font.family": "sans-serif"})
        shadow = [pe.withStroke(linewidth=2.5, foreground="#000000", alpha=0.85)]
        fig, ax = plt.subplots(figsize=(10, 7.2))
        fig.patch.set_facecolor("#04060a")
        ax.set_facecolor("#04060a")
        ax.imshow(static_sky, cmap="gray", norm=norm_sky, origin="lower", interpolation="bilinear", alpha=0.75)
        ax.imshow(glow_rgba, origin="lower", interpolation="bilinear")
        ax.plot(obs_px, obs_py, color="#ffffff", lw=1.1, alpha=0.55, zorder=4)

        for i in range(len(obs_px)):
            ax.scatter([obs_px[i]], [obs_py[i]], s=110, facecolors="none", edgecolors="#fde68a", lw=1.1, alpha=0.9, zorder=5)
            dy_l = 13 if i % 2 == 0 else -17
            ax.text(obs_px[i], obs_py[i] + dy_l, Time(obs_mjds[i], format="mjd").iso,
                    color="#f8fafc", fontsize=9.5, ha="center", va="center", path_effects=shadow, zorder=6)

        if next_px is not None:
            vx, vy = next_px[0] - obs_px[-1], next_px[1] - obs_py[-1]
            nv = np.hypot(vx, vy) + 1e-6
            ex, ey = obs_px[-1] + (vx / nv) * min(nv, 48.0), obs_py[-1] + (vy / nv) * min(nv, 48.0)
            ax.annotate("", xy=(ex, ey), xytext=(obs_px[-1], obs_py[-1]),
                        arrowprops=dict(arrowstyle="->", color="#fde68a", lw=1.2, ls=":", alpha=0.85))
            ax.text(ex + 4, ey, "Next day", color="#fde68a", fontsize=9.5, va="center", path_effects=shadow)

        h, w = static_sky.shape
        pad = 55
        ax.set_xlim(max(0, min(obs_px) - pad), min(w - 1, max(obs_px) + pad + 45))
        ax.set_ylim(max(0, min(obs_py) - pad), min(h - 1, max(obs_py) + pad))
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.03, 0.94, title, transform=ax.transAxes, color="#ffffff", fontsize=15, fontweight="bold", va="top", path_effects=shadow)
        ax.text(0.03, 0.875, subtitle, transform=ax.transAxes, color="#cbd5e1", fontsize=9.5, va="top", path_effects=shadow)
        ax.set_xticks([]); ax.set_yticks([])
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        plt.savefig(out_path, dpi=200, facecolor="#04060a", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        return out_path
