import os
import sys
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from discovery_engine import analyze_star_system


def run_cvz_batch_hunt(ra_center: float = 90.0, dec_center: float = -66.56, radius_deg: float = 1.5, max_stars: int = 8):
    """
    สแกนดาวฤกษ์สว่างในโซน TESS Continuous Viewing Zone (CVZ) ที่ดาวเทียมจ้องมองต่อเนื่องทั้งปี
    เพื่อคัดกรองหาสัญญาณดาวเคราะห์ที่ยังไม่มีในฐานข้อมูล NASA (SNR >= 6.5)
    """
    print(f"กำลังค้นหาดาวฤกษ์เป้าหมายในโซน TESS CVZ (RA={ra_center}, Dec={dec_center}, r={radius_deg}°) ...")
    coord = SkyCoord(ra=ra_center * u.deg, dec=dec_center * u.deg, frame="icrs")
    tbl = Catalogs.query_region(coord, radius=radius_deg * u.deg, catalog="Tic")

    # กรองเฉพาะดาวสว่างปานกลาง-มาก (Tmag < 11.5) และขนาดเล็ก-กลาง (rad < 1.3 R_sun) เพื่อให้เห็น Transit ชัด
    targets = []
    for row in tbl:
        tmag = row["Tmag"]
        rad = row["rad"]
        if np.isfinite(tmag) and tmag < 11.5 and (not np.isfinite(rad) or rad < 1.3):
            targets.append((float(tmag), f"TIC {int(row['ID'])}"))

    targets.sort()
    selected = [t[1] for t in targets[:max_stars]]
    print(f"คัดเลือกได้ {len(selected)} ดวงแรก เริ่มสแกนหาดาวเคราะห์...\n")

    new_candidates = []
    for star in selected:
        try:
            findings = analyze_star_system(star, max_planets=1, min_p=0.8, max_p=15.0)
            for f in findings:
                if f["status"] == "UNCATALOGUED":
                    new_candidates.append(f)
        except Exception as e:
            print(f"  ข้าม {star}: {e}")

    print("\n================ สรุปผล Batch TESS CVZ Hunt ================")
    print(f"สแกนทั้งหมด: {len(selected)} ดวง | พบผู้ต้องสงสัยใหม่ (SNR >= 6.5 & UNCATALOGUED): {len(new_candidates)} ดวง")
    for nc in new_candidates:
        print(f" -> {nc['target']} | P={nc['period']:.4f}d | {nc['ptype']} (~{nc['r_earth']:.2f} R_earth) | {nc['hz']}")
    return new_candidates


if __name__ == "__main__":
    run_cvz_batch_hunt(max_stars=5)
