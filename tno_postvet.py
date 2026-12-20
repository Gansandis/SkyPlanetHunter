#!/usr/bin/env python3
"""Automated TNO post-run summary: saves ALL rows (Tier A/B/C/TAGGED) to CSV,
auto-checks SkyBoT + Legacy Survey DR10 on Top 8 Tier A, and sends 1 TG report to TNO=5.
"""
import csv, io, json, math, os, sys, urllib.parse, urllib.request
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image


def load_rows(paths):
    rows, bad = [], 0
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                bad += 1
    return rows, bad


def calc_ratio(r):
    snrs = r.get("sum_snrs") or []
    valid = [float(x) for x in snrs if x is not None and math.isfinite(float(x))]
    if not valid:
        return None
    exp = sum(valid) / math.sqrt(len(valid))
    if abs(exp) < 1e-6:
        return None
    return float(r.get("stack_snr", 0.0)) / exp


def skybot_check(ra, dec, mjd0, radius=60):
    try:
        r = requests.get(
            "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php",
            params={
                "-ep": float(mjd0) + 2400000.5,
                "-ra": float(ra),
                "-dec": float(dec),
                "-rs": radius,
                "-mime": "text",
                "-output": "object",
                "-loc": "807",
            },
            timeout=25,
        )
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        if lines and "No solar system object" not in r.text:
            return lines[0][:32]
        return "NONE"
    except Exception:
        return "ERR"


try:
    from kaggle_secrets import UserSecretsClient as _USC
    _sc = _USC()
    for _k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        if not os.environ.get(_k):
            try:
                _v = _sc.get_secret(_k)
                if _v:
                    os.environ[_k] = _v
            except Exception:
                pass
except Exception:
    pass


def send_tg_photo(png_path, caption):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "-1006075645389").strip() or "-1006075645389"
    if not tok:
        print("[TG SKIP] TELEGRAM_BOT_TOKEN not set\n" + caption)
        return False
    url = f"https://api.telegram.org/bot{tok}/sendPhoto"
    with open(png_path, "rb") as f:
        r = requests.post(
            url,
            data={"chat_id": chat, "message_thread_id": "5", "caption": caption[:1000]},
            files={"photo": f},
            timeout=30,
        )
    print(f"[TG POSTVET] HTTP {r.status_code}")
    return r.status_code == 200


def send_tg_text(text):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "-1006075645389").strip() or "-1006075645389"
    if not tok:
        print("[TG SKIP] TELEGRAM_BOT_TOKEN not set\n" + text)
        return False
    data = urllib.parse.urlencode({
        "chat_id": chat,
        "message_thread_id": "5",
        "text": text[:3900],
    }).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendMessage", data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        print(f"[TG TEXT] HTTP {r.status}")
        return True


def main():
    in_paths = sys.argv[1:] or [
        "/kaggle/working/tno_hits_w0.jsonl",
        "/kaggle/working/tno_hits_w1.jsonl",
    ]
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp")
    out_csv = out_dir / "tno_postvet_all.csv"
    out_png = out_dir / "tno_postvet_top8_dr10.png"

    rows, bad = load_rows(in_paths)
    if not rows:
        send_tg_text("TNO POST-VET: no JSONL rows found.")
        return

    def sig(r):
        return (
            round(float(r.get("x0", 0)), 1),
            round(float(r.get("y0", 0)), 1),
            round(float(r.get("vx", 0)), 2),
            round(float(r.get("vy", 0)), 2),
            round(float(r.get("stack_snr", 0)), 2),
        )

    sig_fields = {}
    for r in rows:
        sig_fields.setdefault(sig(r), set()).add(r.get("field"))
    dup_groups = sum(1 for fs in sig_fields.values() if len(fs) > 1)
    tags = Counter(str(r.get("vet_tag")) for r in rows)
    tier_counts = Counter()
    tier_a = []

    fields = [
        "tier", "is_dup", "vet_tag", "field", "band",
        "obj_ra", "obj_dec", "mjd0", "stack_snr", "ratio",
        "det_nights", "in_bounds", "vx", "vy", "sum_snrs", "skybot",
    ]
    for r in rows:
        ratio = calc_ratio(r)
        is_dup = len(sig_fields[sig(r)]) > 1
        tag = str(r.get("vet_tag"))
        det = int(r.get("det_nights") or 0)
        inb = int(r.get("in_bounds") or 0)
        snr = float(r.get("stack_snr") or 0.0)

        if tag != "PASS":
            tier = "TAGGED"
        elif (not is_dup) and det >= 4 and inb >= 4 and 6.0 <= snr <= 35.0 and ratio is not None and 0.55 <= ratio <= 1.55:
            tier = "A"
        elif (not is_dup) and det >= 4:
            tier = "B"
        else:
            tier = "C"

        r["_tier"] = tier
        r["_is_dup"] = is_dup
        r["_ratio"] = ratio
        r["_skybot"] = ""
        tier_counts[tier] += 1
        if tier == "A":
            tier_a.append(r)

    # Rank Tier A: highest det/inb, then ratio closest to 1.0
    tier_a.sort(
        key=lambda r: (
            int(r.get("det_nights") or 0),
            int(r.get("in_bounds") or 0),
            -abs((r["_ratio"] if r["_ratio"] is not None else 9.0) - 1.0),
        ),
        reverse=True,
    )
    top = tier_a[:8]
    for r in top:
        r["_skybot"] = skybot_check(r["obj_ra"], r["obj_dec"], r["mjd0"])

    # Save ALL rows (nothing dropped) with tier + ratio + skybot (for Top 8)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({
                "tier": r["_tier"],
                "is_dup": r["_is_dup"],
                "vet_tag": r.get("vet_tag"),
                "field": r.get("field"),
                "band": r.get("band"),
                "obj_ra": r.get("obj_ra"),
                "obj_dec": r.get("obj_dec"),
                "mjd0": r.get("mjd0"),
                "stack_snr": r.get("stack_snr"),
                "ratio": f"{r['_ratio']:.3f}" if r["_ratio"] is not None else "",
                "det_nights": r.get("det_nights"),
                "in_bounds": r.get("in_bounds"),
                "vx": r.get("vx"),
                "vy": r.get("vy"),
                "sum_snrs": r.get("sum_snrs"),
                "skybot": r["_skybot"],
            })

    n_sb_none = sum(1 for r in top if r["_skybot"] == "NONE")
    tag_line = ", ".join(f"{k}={v:,}" for k, v in tags.most_common(6))
    summary = (
        f"TNO POST-VET REPORT (ALL KEPT)\n"
        f"Rows: {len(rows):,} (bad={bad}) | dup_groups={dup_groups}\n"
        f"Tags: {tag_line}\n"
        f"Tiers: A={tier_counts['A']} | B={tier_counts['B']} | C={tier_counts['C']} | TAGGED={tier_counts['TAGGED']}\n"
        f"Top {len(top)} Tier A checked | SkyBoT NONE={n_sb_none}\n"
        f"CSV: {out_csv.name}"
    )
    print(summary)

    if not top:
        send_tg_text(summary)
        return

    cols = min(4, len(top))
    rows_g = math.ceil(len(top) / cols)
    fig, axes = plt.subplots(rows_g, cols, figsize=(3.2 * cols, 3.5 * rows_g), facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    fig.subplots_adjust(wspace=0.12, hspace=0.34, top=0.84, bottom=0.05, left=0.03, right=0.97)
    fig.suptitle(f"TNO Post-Vet Top {len(top)} Tier A (Legacy Survey DR10 25\"x25\")", fontsize=12, fontweight="bold")

    for ax, r in zip(axes, top):
        ra, dec = float(r["obj_ra"]), float(r["obj_dec"])
        url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra}&dec={dec}&layer=ls-dr10&pixscale=0.262&size=96"
        try:
            resp = requests.get(url, timeout=20)
            img = np.array(Image.open(io.BytesIO(resp.content)))
            ax.imshow(img, origin="upper")
            c = img.shape[0] // 2
            for x0, x1, y0, y1 in [(c-10, c-4, c, c), (c+4, c+10, c, c), (c, c, c-10, c-4), (c, c, c+4, c+10)]:
                ax.plot([x0, x1], [y0, y1], color="red", lw=1.3)
        except Exception:
            ax.text(0.5, 0.5, "DR10 ERR", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_title(
            f"{r['field']}\nSNR={float(r['stack_snr']):.1f} r={r['_ratio']:.2f} {r['det_nights']}/{r['in_bounds']} | SB:{r['_skybot']}",
            fontsize=8.2, pad=4,
        )
        ax.set_xticks([]); ax.set_yticks([])

    for ax in axes[len(top):]:
        ax.axis("off")

    fig.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)
    send_tg_photo(str(out_png), summary)


if __name__ == "__main__":
    main()
