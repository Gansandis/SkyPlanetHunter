# Sky Planet Hunter

<a href="https://colab.research.google.com/github/Gansandis/SkyPlanetHunter/blob/main/launch_app.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

End-to-end GPU-accelerated astronomical discovery suite for detecting **moving Solar System objects** (asteroids, dwarf planets, TNOs) and **exoplanet systems** from free archival space and ground telescope data (**NASA NEOWISE**, **DECam / NOIRLab**, and **NASA TESS**).

## 1. Solar System Moving Object & Orbit Pipeline (`sky_hunter.py`)
- **NASA NEOWISE (W1):** Blind 2-stage GPU Median Shift-and-Stack recovered Asteroid *(1284) Latvia* (`V = 15.07 mag`) with `0.91 px` accuracy, `SNR = 103`, AI `RealBogusNet` confidence **`99.7%`**, and `+1 day` 2-body Newtonian orbit prediction error of **`0.7 arcsec` (`0.2 px`)** vs. NASA JPL Horizons.
- **DECam / NOIRLab (4m Blanco):** Recovered faint Asteroid *2019 GD160* (`V = 21.94 mag`, invisible in single frames) at `SNR = 9.9` and fine-tuned `rb_model_decam.pt` confidence **`99.39% Real`** (`0.45%` dipole, `0.80%` noise).

<img src="./latvia_clean_plate.png" width="100%">

## 2. Exoplanet & Multi-Planet System Hunter (`exoplanet_hunter.py`)
- **Hot Jupiter (`WASP-18 b`):** Detected from 18,299 NASA TESS points with period `0.94109 d` (NASA truth `0.94145 d`, ~31s error).
- **Multi-Planet Terrestrial System (`L 98-59`):** Recovered all 3 Earth-sized planets across 3 stitched TESS sectors (47,583 points) via iterative BLS + `mask_planet`: `c` (`3.6905 d`, `1.24 R_earth`), `d` (`7.4510 d`, `0.94 R_earth`), and `b` (`0.72 R_earth`, `0.045%` transit depth, caught at 2x harmonic `4.5067 d`).

<img src="./wasp18_transit.png" width="100%">

<img src="./l98_59_multiplanet.png" width="100%">


## 3. Blind Discovery & IAU MPC 80-Column Reporting (`hunt.py`, `mpc_reporter.py`)

- **Automated DECam Sweep:** Runs full-frame tiled GPU Shift-and-Stack with `11x11` stationary star masking and `RealBogusNet` (`rb_model_decam.pt`) filtering, cross-matched against IMCCE SkyBoT to isolate unknown candidates.
- **IAU Standard Output:** Generates compliant **MPC 1992 80-column** astrometric observation reports (`mpc_report.txt`) with Observatory Code `W84` (CTIO Blanco 4m) and `C51` (NEOWISE).

## Quickstart

    # 1) Solar System Hunter (NEOWISE / DECam)
    from sky_hunter import SkyPlanetHunter
    hunter = SkyPlanetHunter(model_path="rb_model_decam.pt")
    frames, mjds, wcs, band = hunter.fetch_decam_visit(150.119, 2.206, max_frames=6)

    # 2) Exoplanet Hunter (NASA TESS)
    from exoplanet_hunter import ExoplanetHunter
    eh = ExoplanetHunter()
    lc, _ = eh.fetch_tess_lightcurve("WASP-18")
    res = eh.search_transit_bls(lc, min_period=0.5, max_period=5.0)
