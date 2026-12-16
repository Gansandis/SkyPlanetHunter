import os
import requests


def send_alert(title: str, message: str, image_path: str = None):
    """ส่งแจ้งเตือนพร้อมแนบภาพกราฟเข้า Discord / Telegram พร้อมพิมพ์สถานะลง Log"""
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

    # 2) Telegram Bot
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tg_token or not tg_chat:
        print(f"[Notifier] Telegram skipped (token_set={bool(tg_token)}, chat_id_set={bool(tg_chat)})")
        return

    try:
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                r = requests.post(
                    f"https://api.telegram.org/bot{tg_token}/sendPhoto",
                    data={"chat_id": tg_chat, "caption": f"{title}\n{message}"[:1000]},
                    files={"photo": f},
                    timeout=20,
                )
        else:
            r = requests.post(
                f"https://api.telegram.org/bot{tg_token}/sendMessage",
                json={"chat_id": tg_chat, "text": f"{title}\n{message}"[:4000]},
                timeout=20,
            )
        print(f"[Notifier] Telegram HTTP {r.status_code} | {r.text[:150]}")
    except Exception as e:
        print(f"[Notifier] Telegram error: {e}")
