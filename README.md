# Sky Planet Hunter

<a href="https://colab.research.google.com/github/Gansandis/SkyPlanetHunter/blob/main/launch_app.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

End-to-end GPU-accelerated astronomical discovery suite for detecting **moving Solar System objects** (asteroids, dwarf planets, TNOs) and **exoplanet / multi-planet systems** from free archival space and ground telescope data (**NASA NEOWISE**, **DECam / NOIRLab 4m**, **NASA TESS**, **DESI Legacy Survey DR10**, and **NASA Exoplanet Archive**).

---

## Project Modules

| File | Purpose |
| :--- | :--- |
| `app.py` | Interactive 2-tab **Gradio Web UI** (Solar System + Exoplanet Discovery Engine) |
| `launch_app.ipynb` | 1-click Google Colab launcher (`T4 GPU`) |
| `sky_hunter.py` | Core GPU Shift-and-Stack, 2-Body orbit fitting, and `RealBogusNet` CNN |
| `hunt.py` | Full-frame `1024x1024` DECam blind discovery sweep + SkyBoT & Legacy Survey DR10 vetting |
| `mpc_reporter.py` | Standard **IAU MPC 1992 80-column** astrometric observation formatter (`W84` / `C51`) |
| `exoplanet_hunter.py` | NASA TESS light-curve fetcher, BLS transit search, and iterative `mask_planet` |
| `discovery_engine.py` | Star profile (MAST TIC), Habitable Zone estimator, and NASA Exoplanet Archive matcher |
| `batch_tess_hunt.py` | Automated batch hunter for bright stars in the **TESS Continuous Viewing Zone (CVZ)** |
| `identifier.py` | Multi-catalog sky object identifier (**SkyBoT** + **NASA NED** + **MAST TIC**) |

---

## 1. Solar System Moving Object & Orbit Pipeline (`sky_hunter.py`)

- **NASA NEOWISE (W1):** Blind 2-stage GPU Median Shift-and-Stack recovered Asteroid `(1284) Latvia` (`V = 15.07 mag`) with `0.91 px` accuracy, `SNR = 103`, AI `RealBogusNet` confidence `99.7%`, and `+1 day` 2-body Newtonian orbit prediction error of **`0.7 arcsec` (`0.2 px`)** vs. NASA JPL Horizons.
- **DECam / NOIRLab (4m Blanco):** Recovered faint Asteroid `2019 GD160` (`V = 21.94 mag`, invisible in single frames) at `SNR = 9.9` and fine-tuned `rb_model_decam.pt` confidence **`99.39%` Real** (`0.45%` dipole, `0.80%` noise).

<img src="./latvia_clean_plate.png" width="100%">

---

## 2. Exoplanet & Discovery Engine (`exoplanet_hunter.py`, `discovery_engine.py`, `batch_tess_hunt.py`)

- **Hot Jupiter (`WASP-18 b`):** Detected from `18,299` NASA TESS points with period `0.94109 d` (NASA truth `0.94145 d`, ~31s error).
- **Multi-Planet Terrestrial System (`L 98-59`):** Recovered all 3 Earth-sized planets across stitched TESS sectors via iterative BLS + `mask_planet` and matched against the NASA Exoplanet Archive (`pscomppars` & `toi`):
  - `L 98-59 c`: `3.6900 d` (`SNR = 26.3`, `~1.29 R_earth`)
  - `L 98-59 d`: `7.4512 d` (`SNR = 13.5`, `~1.01 R_earth`)
  - `L 98-59 b`: `2.2533 d` (`SNR = 10.0`, `~0.68 R_earth`)

<img src="./wasp18_transit.png" width="100%">
<img src="./l98_59_multiplanet.png" width="100%">

---

## 3. Blind Discovery & IAU MPC 80-Column Reporting (`hunt.py`, `mpc_reporter.py`)

- **Automated DECam Sweep:** Runs full-frame `1024x1024` tiled GPU Shift-and-Stack with `11x11` stationary star masking, SkyBoT cross-matching, and automatic 3-panel **DESI Legacy Survey DR10** reference vetting.
- **IAU Standard Output:** Generates compliant **MPC 1992 80-column** astrometric observation reports (`mpc_report.txt`) with Observatory Codes `W84` (CTIO Blanco 4m) and `C51` (WISE/NEOWISE).

---

## 4. Quickstart

```python
# 1) Launch the Interactive Gradio Web App
!python3 app.py

# 2) Blind DECam Sweep + IAU MPC 80-Column Report
from hunt import run_blind_hunt
run_blind_hunt(ra_deg=150.14000, dec_deg=2.10166, max_frames=6, v_max=115.0)

# 3) Exoplanet Discovery Engine + NASA Archive Cross-Match
from discovery_engine import analyze_star_system
analyze_star_system("L 98-59", max_planets=3, min_p=1.5, max_p=10.0)
```
