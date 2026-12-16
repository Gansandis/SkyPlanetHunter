# Sky Planet Hunter

GPU-accelerated Shift-and-Stack, 2-Channel Real/Bogus CNN, and 2-Body Newtonian Orbit Fitting pipeline for detecting faint asteroids, dwarf planets, and TNOs from NASA NEOWISE and DECam (NOIRLab) archival FITS data.

## Verified Benchmarks
- NASA NEOWISE (W1): Blind detection of Asteroid (1284) Latvia (V = 15.07 mag) with 0.91 px accuracy, SNR = 103, AI 99.7% Real, and +1 day orbit error of 0.7 arcsec (0.2 px) vs. NASA JPL Horizons.
- DECam / NOIRLab (4m Blanco): Recovered faint Asteroid 2019 GD160 (V = 21.94 mag, invisible in single frames) at SNR = 9.9 and fine-tuned rb_model_decam.pt confidence 99.39% Real (0.45% dipole, 0.80% noise).

## Quickstart

    from sky_hunter import SkyPlanetHunter

    hunter = SkyPlanetHunter(model_path="rb_model_decam.pt")
    frames, mjds, wcs, band = hunter.fetch_decam_visit(150.119, 2.206, max_frames=6)
    static_sky, diff_clean = hunter.prepare_diff_stack(frames)
    dt_hr = (mjds - mjds[0]) * 24.0
    px, py, vel, snr, _ = hunter.shift_and_stack_gpu(diff_clean, dt_hr, vx_range=(-18, 18), vy_range=(-18, 18))
    prob = hunter.score_candidate(diff_clean, dt_hr, px, py, vel)
    print(f"SNR={snr:.1f} | AI Real={prob:.1f}% | vel={vel}")
