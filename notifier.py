import os
import requests


def _resolve_topic_id(title: str, topic: str = None):
    """Auto-route Telegram alerts to Topic (message_thread_id) from title/topic."""
    key = (topic or "").strip().lower()
    t = (title or "").lower()

    if not key:
        if any(k in t for k in ["seti", "radio", "technosignature"]):
            key = "seti"
        elif any(k in t for k in ["tno", "dwarf planet", "decam", "moving object"]):
            key = "tno"
        elif any(k in t for k in ["microlensing", "brightening", "flare", "outburst", "asymmetric dip", "debris", "anomaly"]):
            key = "anomaly"
        elif any(k in t for k in ["ttv", "orbit", "ztf", "centroid", "deep"]):
            key = "deep"
        elif any(k in t for k in ["sky planet hunter", "รายงานรอบสแกน", "tess", "eclipsing", "data gap", "variable", "alias"]):
            key = "tess"

    env_map = {
        "tess": "TG_TOPIC_TESS",
        "anomaly": "TG_TOPIC_ANOMALY",
        "tno": "TG_TOPIC_TNO",
        "seti": "TG_TOPIC_SETI",
        "deep": "TG_TOPIC_DEEP",
    }
    env_name = env_map.get(key)
    if not env_name:
        return None
    raw = os.getenv(env_name, "").strip()
    return int(raw) if raw.isdigit() else None


def send_alert(title: str, message: str, image_path: str = None, topic: str = None):
    """ส่งแจ้งเตือนพร้อมแนบภาพกราฟเข้า Discord / Telegram (รองรับ Topics) พร้อมพิมพ์สถานะลง Log"""
    full_text = f"**{title}**\n{message}"

    # 1) Discord Webhook
    discord_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        try:
            if image_path and os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    r = requests.post(
                        discord_url,
                        data={"content": full_text[:1950]},
                        files={"file": (os.path.basename(image_path), f, "image/png")},
                        timeout=20,
                    )
            else:
                r = requests.post(discord_url, json={"content": full_text[:1950]}, timeout=20)
            print(f"[Notifier] Discord HTTP {r.status_code}")
        except Exception as e:
            print(f"[Notifier] Discord error: {e}")

    # 2) Telegram Bot (รองรับ message_thread_id สำหรับ Group Topics)
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tg_token or not tg_chat:
        print(f"[Notifier] Telegram skipped (token_set={bool(tg_token)}, chat_id_set={bool(tg_chat)})")
        return

    thread_id = _resolve_topic_id(title, topic=topic)
    try:
        if image_path and os.path.exists(image_path):
            data = {"chat_id": tg_chat, "caption": f"{title}\n{message}"[:1000]}
            if thread_id is not None:
                data["message_thread_id"] = thread_id
            with open(image_path, "rb") as f:
                r = requests.post(
                    f"https://api.telegram.org/bot{tg_token}/sendPhoto",
                    data=data,
                    files={"photo": f},
                    timeout=20,
                )
        else:
            payload = {"chat_id": tg_chat, "text": f"{title}\n{message}"[:4000]}
            if thread_id is not None:
                payload["message_thread_id"] = thread_id
            r = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json=payload,
                timeout=20,
            )
        print(f"[Notifier] Telegram HTTP {r.status_code} (topic={thread_id}) | {r.text[:150]}")
    except Exception as e:
        print(f"[Notifier] Telegram error: {e}")
