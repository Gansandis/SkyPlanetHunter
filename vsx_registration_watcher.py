"""
vsx_registration_watcher.py

ตรวจสอบวันละ 1 ครั้งว่า AAVSO VSX เปิดรับสมัครบัญชีใหม่ (หรือย้ายขึ้น VSX 2.0) แล้วหรือยัง
พร้อมส่งแจ้งเตือนรายวันเข้า Telegram เตือนให้จดทะเบียนผลงานที่รอส่งใน discoveries/*/vsx_submission.json
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime, timezone

import requests

from notifier import send_alert

VSX_REG_URL = "https://vsx.aavso.org/index.php?view=registration.top"
VSX_SUBMIT_URL = "https://vsx.aavso.org/index.php?view=submit.top"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def check_vsx_registration_status() -> tuple[str, str]:
    """
    ตรวจหน้าสมัครบัญชี VSX:
    คืนค่า (status, detail) โดย status เป็น:
      - "OPEN"     : เปิดรับสมัครแล้ว (ไม่พบข้อความ Registration Closed และเจอฟอร์มสมัคร)
      - "CLOSED"   : ยังปิดรับสมัครชั่วคราว (VSX 2.0 migration)
      - "UNKNOWN"  : เชื่อมต่อไม่ได้ / ติด block / ตอบกลับผิดปกติ
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    }
    try:
        r = requests.get(VSX_REG_URL, headers=headers, timeout=20, allow_redirects=True)
        txt = r.text or ""
        low = txt.lower()
        if r.status_code != 200:
            return "UNKNOWN", f"HTTP {r.status_code}"
        if "just a moment" in low or "cf-browser-verification" in low:
            return "UNKNOWN", "Cloudflare challenge (เช็กจากหน้าเว็บด้วยมือ)"
        if "registration closed" in low or "not accepting new account registrations" in low or "account creation has been disabled" in low:
            return "CLOSED", "ยังปิดรับสมัครชั่วคราว (กำลังอัปเกรดเป็น VSX 2.0)"
        if "preparing-for-vsx-2-0" in low:
            return "CLOSED", "ยังปิดรับสมัครชั่วคราว (VSX 2.0)"
        if "register" in low and ("password" in low or "e-mail" in low or "email" in low or "aavso.org/v2" in r.url.lower()):
            return "OPEN", f"เปิดรับสมัครแล้ว! ({r.url})"
        return "UNKNOWN", f"ไม่แน่ใจสถานะ (HTTP 200, len={len(txt)})"
    except Exception as e:
        return "UNKNOWN", f"เชื่อมต่อไม่ได้: {e}"


def load_pending_discoveries() -> list[dict]:
    pending = []
    pattern = os.path.join(BASE_DIR, "discoveries", "*", "vsx_submission.json")
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if str(data.get("status", "")).upper() != "SUBMITTED":
                data["_path"] = path
                pending.append(data)
        except Exception as e:
            print(f"[VSX Watcher] skip {path}: {e}")
    return pending


def main():
    pending = load_pending_discoveries()
    if not pending:
        print("[VSX Watcher] ไม่มีผลงานรอจดทะเบียน (ทุกชิ้น SUBMITTED แล้ว) — จบการทำงาน")
        return

    status, detail = check_vsx_registration_status()
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[VSX Watcher] {now_str} | status={status} | detail={detail} | pending={len(pending)}")

    names = ", ".join(d.get("primary_name", "?") for d in pending)
    first = pending[0]
    dossier_url = first.get("github_dossier_url", "https://github.com/Gansandis/SkyPlanetHunter/tree/main/discoveries")

    if status == "OPEN":
        title = f"🎉🚨 [VSX เปิดรับสมัครแล้ว!!] รีบจดทะเบียนผลงานแรก {names}"
        msg = (
            f"AAVSO VSX เปิดรับสมัคร/เชื่อมต่อบัญชีแล้ว! ({now_str})\n"
            f"• รายละเอียด: {detail}\n"
            f"• ผลงานที่รอจดทะเบียน ({len(pending)} รายการ): {names}\n"
            f"• คาบ: {first.get('period_days')} วัน | พิกัด: {first.get('coords_j2000')} ({first.get('var_type')})\n"
            f"• ลิงก์สมัคร/ส่งฟอร์ม: {VSX_SUBMIT_URL}\n"
            f"• ข้อมูล+กราฟพร้อมส่งบน GitHub: {dossier_url}\n"
            f"*(เมื่อจดทะเบียนเสร็จแล้ว แก้ status ใน vsx_submission.json เป็น \"SUBMITTED\" เพื่อปิดการเตือนและขึ้นโชว์เป็นผลงานแรก!)*"
        )
    else:
        badge = "⏳" if status == "CLOSED" else "⚠️"
        title = f"{badge} [เตือนรายวัน: รอจดทะเบียน VSX] {names}"
        msg = (
            f"สรุปเช็กสถานะ AAVSO VSX ประจำวัน ({now_str})\n"
            f"• สถานะ VSX: {detail}\n"
            f"• ผลงานที่รอจดทะเบียน ({len(pending)} รายการ): {names} (Eccentric EB, P={first.get('period_days')} d)\n"
            f"• เก็บข้อมูล+กราฟพร้อมส่งไว้ครบแล้วที่: {dossier_url}\n"
            f"• เช็กหน้าสมัคร/VSX 2.0: {VSX_REG_URL}\n"
            f"• เมื่อ VSX เปิดรับสมัคร ระบบจะแจ้งเตือนด่วนทันที!"
        )

    # ส่งเข้าห้อง DEEP (topic="deep")
    send_alert(title, msg, topic="deep")


if __name__ == "__main__":
    main()
