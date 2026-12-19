try:
    from tess_anomaly_vetter import detect_optical_anomalies
except Exception:
    detect_optical_anomalies = None

import os
import sys
import io
import json
import requests
import numpy as np
import matplotlib.pyplot as plt
import lightkurve as lk
from PIL import Image as PILImage
from datetime import datetime, timezone
from astropy.coordinates import SkyCoord
from astropy.time import Time
import astropy.units as u
from astroquery.mast import Catalogs


def _lookup_wiserep_tns(ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0) -> str:
    """Return short WISeREP/TNS label if matched, else empty string. Never raises."""
    try:
        import csv, io, requests
        url = (
            "https://www.wiserep.org/search?"
            f"ra={ra_deg:.6f}&decl={dec_deg:.6f}&radius={radius_arcsec}&radius_coords=arcsec"
            "&format=csv&display[redshift]=1&display[type]=1"
        )
        r = requests.get(url, headers={"User-Agent": "SkyPlanetHunter/1.0"}, timeout=10)
        if r.status_code != 200 or not r.text.strip():
            return ""
        rows = list(csv.DictReader(io.StringIO(r.text)))
        if not rows:
            return ""
        row = rows[0]
        name = (row.get("IAU name") or row.get("Name") or row.get("Internal name/s") or "").strip()
        otype = (row.get("Obj. Type") or row.get("Type") or "").strip()
        z = (row.get("Redshift") or "").strip()
        if not name:
            return ""
        extra = []
        if otype and otype not in ("-", "None"):
            extra.append(otype)
        if z and z not in ("-", "None"):
            extra.append(f"z={z}")
        return f" | TNS/WISeREP: {name} ({', '.join(extra)})" if extra else f" | TNS/WISeREP: {name}"
    except Exception:
        return ""

