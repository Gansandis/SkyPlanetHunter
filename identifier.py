import numpy as np
from astropy.coordinates import SkyCoord, get_constellation
from astropy.time import Time
import astropy.units as u
from astroquery.imcce import Skybot
from astroquery.ipac.ned import Ned
from astroquery.mast import Catalogs


NED_THAI = {
    "G": "กาแล็กซี (Galaxy)",
    "GPair": "คู่กาแล็กซี (Galaxy Pair)",
    "GTrpl": "กลุ่มกาแล็กซี (Galaxy Triple)",
    "GGroup": "กลุ่มกาแล็กซี (Galaxy Group)",
    "GClstr": "กระจุกกาแล็กซี (Galaxy Cluster)",
    "QSO": "ควอซาร์ (Quasar)",
    "Neb": "เนบิวลา (Nebula)",
    "HII": "เนบิวลาสว่าง / แหล่งกำเนิดดาว (HII Region / Nebula)",
    "PN": "เนบิวลาดาวเคราะห์ (Planetary Nebula)",
    "SNR": "ซากซูเปอร์โนวา (Supernova Remnant)",
    "*": "ดาวฤกษ์ (Star)",
    "*Cl": "กระจุกดาว (Star Cluster)",
    "IrS": "แหล่งกำเนิดรังสีอินฟราเรด (Infrared Source)",
    "RadioS": "แหล่งกำเนิดคลื่นวิทยุ (Radio Source)",
    "UvES": "แหล่งกำเนิดรังสี UV (UV Source)",
}


def identify_sky_object(ra_deg: float, dec_deg: float, mjd: float = None, radius_arcsec: float = 15.0) -> dict:
    """
    ระบุตัวตนวัตถุท้องฟ้าทุกชนิดที่พิกัด (RA, Dec) ด้วยฐานข้อมูล NASA + SkyBoT:
    1) SkyBoT -> ดาวเคราะห์น้อย / ดาวเคราะห์แคระ
    2) NASA NED -> เนบิวลา / กาแล็กซี / ควอซาร์ / กระจุกดาว
    3) NASA MAST TIC -> ดาวฤกษ์ / ระบบดาวฤกษ์
    """
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    constellation = get_constellation(coord)
    result = {
        "ra": ra_deg,
        "dec": dec_deg,
        "constellation": constellation,
        "solar_system": [],
        "ned": [],
        "stars": [],
        "summary": "",
    }

    # 1. Solar System (SkyBoT)
    if mjd is not None:
        try:
            tbl_ss = Skybot.cone_search(coord, (radius_arcsec / 3600.0) * u.deg, Time(mjd, format="mjd"))
            for row in tbl_ss:
                result["solar_system"].append({
                    "name": str(row["Name"]),
                    "type": str(row["Type"]) if "Type" in tbl_ss.colnames else "Solar System Object",
                })
        except Exception:
            pass

    # 2. Deep-Sky: เนบิวลา, กาแล็กซี, ควอซาร์ (NASA NED)
    try:
        tbl_ned = Ned.query_region(coord, radius=radius_arcsec * u.arcsec)
        if tbl_ned is not None and len(tbl_ned) > 0:
            for row in tbl_ned[:5]:
                otype = str(row["Type"]).strip()
                result["ned"].append({
                    "name": str(row["Object Name"]).strip(),
                    "otype": otype,
                    "thai_type": NED_THAI.get(otype, f"วัตถุท้องฟ้าลึก ({otype})"),
                    "mag": str(row["Magnitude and Filter"]).strip() if "Magnitude and Filter" in tbl_ned.colnames else "",
                })
    except Exception:
        pass

    # 3. ดาวฤกษ์ (NASA MAST TIC)
    try:
        tbl_tic = Catalogs.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="Tic")
        if tbl_tic is not None and len(tbl_tic) > 0:
            row = tbl_tic[0]
            teff = float(row["Teff"]) if np.isfinite(row["Teff"]) else None
            tmag = float(row["Tmag"]) if np.isfinite(row["Tmag"]) else None
            result["stars"].append({
                "tic_id": int(row["ID"]),
                "teff": teff,
                "tmag": tmag,
            })
    except Exception:
        pass

    # สรุปผลให้อ่านง่าย
    if result["solar_system"]:
        ss = result["solar_system"][0]
        result["summary"] = f"วัตถุในระบบสุริยะ: {ss['name']} ({ss['type']}) ในกลุ่มดาว {constellation}"
    elif result["ned"]:
        nd = result["ned"][0]
        mag_str = f" | ความสว่าง {nd['mag']}" if nd["mag"] else ""
        result["summary"] = f"{nd['thai_type']} — ชื่อ: {nd['name']}{mag_str} (กลุ่มดาว {constellation})"
    elif result["stars"]:
        st = result["stars"][0]
        teff_s = f", อุณหภูมิ {st['teff']:.0f} K" if st["teff"] else ""
        mag_s = f", สว่าง {st['tmag']:.1f} mag" if st["tmag"] else ""
        result["summary"] = f"ดาวฤกษ์ TIC {st['tic_id']}{teff_s}{mag_s} (กลุ่มดาว {constellation})"
    else:
        result["summary"] = f"ไม่พบใน SkyBoT, NASA NED และ MAST TIC (กลุ่มดาว {constellation}) — อาจเป็นวัตถุจางมากหรือผู้ต้องสงสัยใหม่!"

    return result


if __name__ == "__main__":
    tests = [
        ("เนบิวลานายพราน (M 42)", 83.8221, -5.3911, None, 60.0),
        ("ระบบดาว L 98-59", 124.5319, -68.3130, None, 15.0),
        ("พิกัดผู้ต้องสงสัย SPH001 (คืน 2023-03-27)", 149.84041, 2.11021, 60030.017, 15.0),
    ]
    for label, ra, dec, mjd, rad in tests:
        res = identify_sky_object(ra, dec, mjd=mjd, radius_arcsec=rad)
        print(f"[{label}]\n  -> {res['summary']}")
