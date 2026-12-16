import os
import requests


def send_alert(title: str, message: str, image_path: str = None):
    """ส่งแจ้งเตือนพร้อมแนบภาพกราฟเข้า Discord Webhook และ/หรือ Telegram Bot (ถ้าตั้งค่า env ไว้)"""
    full_text = f"**{title}**\n{message}"

    # 1) Discord Webhook
    discord_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        try:
            if image_path and os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    requests.post(
                        discord_url,
                        data={"content": full_text[:1950]},
                        files={"file": (os.path.basename(image_path), f, "image/png")},
                        timeout=20,
                    )
            else:
                requests.post(discord_url, json={"content": full_text[:1950]}, timeout=20)
        except Exception as e:
            print(f"[Notifier] Discord warning: {e}")

    # 2) Telegram Bot
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            if image_path and os.path.exists(image_path):
                with open(image_path, "rb") as f:
                    requests.post(
                        f"https://api.telegram.org/bot{tg_token}/sendPhoto",
                        data={"chat_id": tg_chat, "caption": f"{title}\n{message}"[:1000]},
                        files={"photo": f},
                        timeout=20,
                    )
            else:
                requests.post(
                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                    json={"chat_id": tg_chat, "text": f"{title}\n{message}"[:4000]},
                    timeout=20,
                )
        except Exception as e:
            print(f"[Notifier] Telegram warning: {e}")
