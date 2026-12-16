import os
import numpy as np
from astropy.time import Time
from astropy.coordinates import SkyCoord
import astropy.units as u


def format_mpc80_line(
    temp_desig: str,
    mjd: float,
    ra_deg: float,
    dec_deg: float,
    obs_code: str = "W84",
    mag: float = None,
    band: str = "g",
    is_discovery: bool = False,
    note2: str = "C",
) -> str:
    """
    สร้างบรรทัดรายงานตำแหน่งวัตถุท้องฟ้าตามมาตรฐาน IAU MPC 1992 (80 คอลัมน์เป๊ะ)
    อ้างอิง: https://docs.minorplanetcenter.net/mpc-ops-docs/observations/mpc1992-format/
    """
    # Cols 1-5: Packed minor planet number (เว้นว่างสำหรับวัตถุใหม่/ยังไม่ทราบชื่อ)
    col_num = "     "

    # Cols 6-12: Temporary designation (ยาวไม่เกิน 7 ตัวอักษร ชิดซ้ายในคอลัมน์ 6-12)
    clean_desig = "".join(ch for ch in temp_desig if ch.isalnum())[:6]
    if not clean_desig or not clean_desig[0].isalpha():
        clean_desig = "S" + clean_desig[:5]
    col_desig = f"{clean_desig:<7}"

    # Col 13: Discovery asterisk ('*' เฉพาะเฟรมแรกที่รายงาน)
    col_disc = "*" if is_discovery else " "

    # Col 14-15: Note 1 (' '), Note 2 ('C'=CCD, 'S'=Satellite)
    col_notes = f" {note2[0]}"

    # Cols 16-32: Date of observation (YYYY MM DD.dddddd -> 17 ตัวอักษร)
    t = Time(mjd, format="mjd", scale="utc")
    dt = t.datetime
    frac_day = (
        dt.hour / 24.0
        + dt.minute / 1440.0
        + (dt.second + dt.microsecond / 1e6) / 86400.0
    )
    day_val = dt.day + frac_day
    col_date = f"{dt.year:04d} {dt.month:02d} {day_val:09.6f}"

    # Cols 33-44: Observed RA J2000.0 (HH MM SS.ddd -> 12 ตัวอักษร)
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    rh, rm, rs = coord.ra.hms
    col_ra = f"{int(rh):02d} {int(rm):02d} {rs:06.3f}"

    # Cols 45-56: Observed Dec J2000.0 (sDD MM SS.dd -> 12 ตัวอักษร)
    sign = "-" if coord.dec.deg < 0 else "+"
    dd, dm, ds = coord.dec.signed_dms[1:]
    col_dec = f"{sign}{int(dd):02d} {int(dm):02d} {ds:05.2f}"

    # Cols 57-65: 9 blanks
    col_blank1 = " " * 9

    # Cols 66-71: Observed magnitude & band (F5.2, A1 -> 6 ตัวอักษร)
    if mag is not None and np.isfinite(mag):
        b = band[0] if band else " "
        col_mag = f"{mag:5.2f}{b}"
    else:
        col_mag = " " * 6

    # Cols 72-77: 6 blanks
    col_blank2 = " " * 6

    # Cols 78-80: Observatory code (3 ตัวอักษร เช่น W84 = CTIO Blanco 4m DECam, C51 = WISE)
    col_obs = f"{obs_code[:3]:>3}"

    line = (
        col_num
        + col_desig
        + col_disc
        + col_notes
        + col_date
        + col_ra
        + col_dec
        + col_blank1
        + col_mag
        + col_blank2
        + col_obs
    )
    assert len(line) == 80, f"MPC line length must be 80, got {len(line)}: {line!r}"
    return line


def build_mpc_report(
    detections: list,
    obs_code: str = "W84",
    observer: str = "SkyPlanetHunter AI",
    telescope: str = "4.0-m Blanco + DECam",
    catalog: str = "Gaia DR3 / WCS",
) -> str:
    """
    สร้างข้อความรายงาน MPC ฉบับสมบูรณ์พร้อม Header
    detections: list of dict ที่มี keys: desig, mjds, ras, decs, mags (optional), band
    """
    header = [
        f"COD {obs_code}",
        f"CON {observer}",
        f"OBS {observer}",
        f"MEA {observer} (Shift-and-Stack + RealBogusNet)",
        f"TEL {telescope}",
        f"NET {catalog}",
        "ACK SkyPlanetHunter Automated Astrometric Report",
    ]
    note2 = "S" if obs_code == "C51" else "C"
    obs_lines = []
    for det in detections:
        desig = det["desig"]
        mjds = det["mjds"]
        ras = det["ras"]
        decs = det["decs"]
        band = det.get("band", "g")
        mags = det.get("mags", [None] * len(mjds))
        for i, (mjd, ra, dec, mag) in enumerate(zip(mjds, ras, decs, mags)):
            obs_lines.append(
                format_mpc80_line(
                    temp_desig=desig,
                    mjd=float(mjd),
                    ra_deg=float(ra),
                    dec_deg=float(dec),
                    obs_code=obs_code,
                    mag=mag,
                    band=band,
                    is_discovery=(i == 0),
                    note2=note2,
                )
            )
    return "\n".join(header + obs_lines) + "\n"
