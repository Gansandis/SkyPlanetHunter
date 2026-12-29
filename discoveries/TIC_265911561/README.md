# 🏆 First Discovery #1 — `TIC 265911561`
**Uncatalogued Eccentric Detached Eclipsing Binary (`EA`) discovered by `SkyPlanetHunter`**

- **Status:** `PENDING_VSX_SUBMISSION` *(waiting for AAVSO VSX 2.0 account registration to open)*
- **Discovery Date:** 2026-12-29 UTC
- **Discoverer:** `SkyPlanetHunter` (`Gansandis`)

---

## 1. Summary & Physical Parameters

| Field | Value |
|---|---|
| **Primary ID** | `TIC 265911561` |
| **Other Aliases** | `Gaia DR3 2678188812324691456`, `2MASS J22251751+0003251`, `UCAC4 451-130626`, `ATO J336.3229+00.0568` (ATLAS `dubious` 96.7%) |
| **Coordinates (J2000)** | `22 25 17.52 +00 03 25.16` (`RA = 336.323015°`, `Dec = +0.056989°`) |
| **Constellation** | Aquarius (`Aqr`) |
| **Variability Type** | `EA` (Eccentric Detached Eclipsing Binary) |
| **Orbital Period (`P`)** | `5.706047` days (2-yr baseline, TESS Sectors 70, 82, 92; O−C RMS = `1.10 min`, N = 12) |
| **Epoch (`T0`, Primary Min)** | `2460211.2841` BJD_TDB (`BTJD = 3211.284102`) |
| **Magnitude Range (TESS `T`)** | `11.29` (max) – `11.71` (Min I, ΔT ≈ 0.42 mag / 32.0% flux drop) |
| **Secondary Minimum (Min II)** | `11.55 T` (ΔT ≈ 0.26 mag / 21.3% flux drop) at **phase `φ = 0.5160`** |
| **Eclipse Duration** | Primary ~3.3 hr (`2.4%` of P) / Secondary ~3.1 hr (`2.3%` of P) |
| **Eccentricity** | $e \cos\omega \approx +0.0252$ ($e \ge 0.025$) |
| **Host Star (TIC v8.2)** | K-type (`Teff = 5140 K`), `R = 1.08 R_sun`, `d = 212 pc` (~692 ly) |
| **Pixel Centroid Vetting** | **ON-TARGET** (TESS difference-image offset `0.10 px` / `2.2″`, centroid shift `0.1σ`) |

---

## 2. Catalog Verification (0 Hits Across All 15 Catalogs)

Verified on **2026-12-29** (with positive control `TIC 419051464` confirming all queries work):
- **AAVSO VSX (Live `vsx.aavso.org` & VizieR `B/vsx/vsx`):** `0 records` within 1′ (nearest star 5.63′ away)
- **Villanova TESS EB Live Portal & Prša+22 (`J/ApJS/258/16`):** `NOT FOUND`
- **Gaia DR3 (`I/358/varisum`, `I/358/veb`, `I/358/vclassre`, ESA TAP):** `NOT FOUND`
- **ASAS-SN (`II/366/catv2021`), GCVS, ASAS-3, NSVS, Catalina CRTS, ZTF Var (`J/ApJS/249/18`), SIMBAD:** `NOT FOUND`
- **ATLAS (`J/AJ/156/241/table4`):** Listed only as `ATO J336.3229+00.0568` with **`Class = dubious` (96.7%)** and wrong period (`1.757 d`) — never classified as an EB or imported into VSX.

---

## 3. Ready-to-Copy English Remarks for AAVSO VSX

```text
Eccentric detached eclipsing binary (EA) discovered in TESS photometry (Sectors 70, 82, 92; 2023-2025).
Linear ephemeris from 12 primary minima: BJD_TDB = 2460211.2841 + 5.706047 * E (O-C RMS = 1.10 min).
Primary depth ~0.42 mag (32.0%, dur ~3.3 hr); secondary minimum ~0.26 mag (21.3%, dur ~3.1 hr) at phase 0.5160, indicating orbital eccentricity (e cos omega ~ +0.025).
TESS difference-image centroid vetting confirms the eclipses are on-target (offset 0.10 px / 2.2", shift 0.1 sigma).
Note: Listed as ATO J336.3229+00.0568 (Class=dubious, 96.7%, P=1.757 d) in Heinze et al. (2018), never classified as an EB or included in VSX.
```

---

## 4. Supporting Plots & Proof

### Phase-Folded Light Curve & 2-Year O−C Timing
![TIC 265911561 EB Analysis](tic265911561_eb_analysis.png)

### Live AAVSO VSX Search Verification (29 Dec 2026, 23:00 UTC)
![Live AAVSO VSX Proof](tic265911561_vsx_proof.png)
