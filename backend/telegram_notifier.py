# ============================================
#  TELEGRAM NOTIFIER MODULE
#  EYEONCAM - Smart Surveillance System
# ============================================

import io
import os
import sys
import time
from datetime import datetime

import cv2
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.telegram_config import ALERT_COOLDOWN, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  # noqa: E402


class TelegramNotifier:
    """Sends stranger detection alerts via Telegram Bot API."""

    def __init__(self):
        self.bot_token = TELEGRAM_BOT_TOKEN
        self.chat_id = str(TELEGRAM_CHAT_ID).strip()
        self.cooldown = ALERT_COOLDOWN
        self.last_alert_time = 0
        self._enabled = False
        self._init_bot()

    def _init_bot(self):
        if not self.bot_token or self.bot_token == "YOUR_TELEGRAM_BOT_TOKEN_HERE":
            print("[TELEGRAM] ⚠ Bot not configured - alerts disabled")
            self._enabled = False
        else:
            self._enabled = True
            print("[TELEGRAM] ✓ Bot configured and ready")

    @property
    def is_enabled(self):
        return self._enabled

    def _can_send(self):
        return (time.time() - self.last_alert_time) >= self.cooldown

    def _api_url(self, method):
        return f"https://api.telegram.org/bot{self.bot_token}/{method}"

    def send_stranger_alert(self, frame, face_bbox=None, event_id=None, tracking_key=None, extra_caption=""):
        """
        Send a stranger alert with photo to Telegram.

        Returns:
            dict with ok/message_id/chat_id on success, or False/None on failure.
        """
        if not self._enabled or not self._can_send():
            return False

        try:
            alert_frame = frame.copy()
            if face_bbox:
                x1, y1, x2, y2 = [int(v) for v in face_bbox]
                cv2.rectangle(alert_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    alert_frame,
                    "STRANGER DETECTED",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(
                alert_frame,
                timestamp,
                (10, alert_frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            ok, buffer = cv2.imencode(".jpg", alert_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                return False
            photo_bytes = io.BytesIO(buffer.tobytes())
            photo_bytes.name = "stranger_alert.jpg"

            caption = (
                "🚨 *STRANGER DETECTED* 🚨\n\n"
                f"📅 Date: `{datetime.now().strftime('%Y-%m-%d')}`\n"
                f"⏰ Time: `{datetime.now().strftime('%H:%M:%S')}`\n"
                f"📍 Location: Front Door Camera\n\n"
                "⚠️ An unrecognized person was detected."
            )
            if event_id:
                caption += f"\n\nEvent: `{event_id}`"
            if extra_caption:
                caption += f"\n{extra_caption}"

            reply_markup = None
            if event_id:
                reply_markup = {
                    "inline_keyboard": [
                        [
                            {"text": "✅ Known person", "callback_data": f"ev:{event_id}:known"},
                            {"text": "🚫 Ignore", "callback_data": f"ev:{event_id}:ignore"},
                        ],
                        [
                            {"text": "❓ Still a stranger", "callback_data": f"ev:{event_id}:stranger"},
                        ],
                    ]
                }

            data = {
                "chat_id": self.chat_id,
                "caption": caption,
                "parse_mode": "Markdown",
            }
            if reply_markup:
                import json as _json

                data["reply_markup"] = _json.dumps(reply_markup)

            response = requests.post(
                self._api_url("sendPhoto"),
                data=data,
                files={"photo": photo_bytes},
                timeout=15,
            )

            if response.status_code == 200:
                body = response.json()
                msg = body.get("result", {})
                self.last_alert_time = time.time()
                print(f"[TELEGRAM] ✓ Stranger alert sent at {timestamp}")
                return {
                    "ok": True,
                    "message_id": msg.get("message_id"),
                    "chat_id": str(msg.get("chat", {}).get("id", self.chat_id)),
                }

            print(f"[TELEGRAM] ✗ Failed to send: {response.text[:300]}")
            return False
        except Exception as e:
            print(f"[TELEGRAM] ✗ Error sending alert: {e}")
            return False

    def send_test_message(self):
        if not self._enabled:
            print("[TELEGRAM] Bot not configured")
            return False
        try:
            response = requests.post(
                self._api_url("sendMessage"),
                json={
                    "chat_id": self.chat_id,
                    "text": "✅ EYEONCAM Telegram Bot is connected!\n\nYou will receive stranger alerts here.",
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
            if response.status_code == 200:
                print("[TELEGRAM] ✓ Test message sent successfully")
                return True
            print(f"[TELEGRAM] ✗ Test failed: {response.text[:300]}")
            return False
        except Exception as e:
            print(f"[TELEGRAM] ✗ Test error: {e}")
            return False
