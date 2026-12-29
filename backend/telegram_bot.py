# ============================================
#  TELEGRAM BOT MODULE - Command + Alert Review Listener
#  EYEONCAM - Smart Surveillance System
# ============================================

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.telegram_config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID  # noqa: E402

API_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

HELP_TEXT = (
    "EYEONCAM face manager\n"
    "\n"
    "/add <name>            then send a photo of the face\n"
    "                       (or caption a photo with /add <name>)\n"
    "/delete <name>         delete a registered face, then /confirm\n"
    "/rename <old> | <new>  rename a registered face\n"
    "/list                  show registered names\n"
    "/cancel                cancel a pending action\n"
    "/help                  show this message\n"
    "\n"
    "Stranger alerts include buttons: Known person / Ignore / Still a stranger.\n"
    "Tap Known person, then reply with the person's name to enroll them.\n"
    "\n"
    "Anyone can use /help, /list, /add and /cancel.\n"
    "/delete and /rename work only on faces that you added.\n"
    "The admin can manage every face and use the alert buttons."
)


class TelegramBot:
    """Two-way Telegram bot for face management and stranger alert review."""

    def __init__(self, detector, recognizer, database, on_change=None, poll_timeout=25):
        self.detector = detector
        self.recognizer = recognizer
        self.database = database
        self.on_change = on_change
        self.poll_timeout = poll_timeout

        self.allowed_chat_id = str(TELEGRAM_CHAT_ID).strip()
        self.enabled = bool(TELEGRAM_BOT_TOKEN) and TELEGRAM_BOT_TOKEN != "YOUR_TELEGRAM_BOT_TOKEN_HERE"

        self._stop = threading.Event()
        self._thread = None
        self._offset = None
        self._pending = {}  # chat_id -> action dict
        self._pending_alerts = {}  # event_id -> alert context
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._owner_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "data", "telegram_visitor_owners.json"
        )
        self._owner_lock = threading.Lock()

    # ── Lifecycle ───────────────────────────────────────────
    def start(self):
        if not self.enabled:
            print("[TELEGRAM BOT] ⚠ Bot not configured - command listener disabled")
            return False
        if self._thread and self._thread.is_alive():
            return True

        self._set_commands()
        self._skip_backlog()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="telegram-bot", daemon=True)
        self._thread.start()
        print("[TELEGRAM BOT] ✓ Command listener started")
        return True

    def stop(self):
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=self.poll_timeout + 5)
        if thread:
            print("[TELEGRAM BOT] ■ Command listener stopped")

    # ── Alert context registration (called from app loop) ───
    def register_pending_alert(self, event_id, *, tracking_key=None, embedding=None, face_crop=None, bbox=None, message_id=None):
        if not event_id:
            return
        crop_bytes = None
        if face_crop is not None and getattr(face_crop, "size", 0):
            ok, buf = cv2.imencode(".jpg", face_crop)
            if ok:
                crop_bytes = buf.tobytes()
        emb = None
        if embedding is not None:
            try:
                emb = np.array(embedding, dtype=np.float32).reshape(-1)
            except Exception:
                emb = None

        with self._lock:
            self._pending_alerts[str(event_id)] = {
                "event_id": str(event_id),
                "tracking_key": tracking_key,
                "embedding": emb,
                "face_crop_bytes": crop_bytes,
                "bbox": bbox,
                "message_id": message_id,
                "created_at": time.time(),
                "status": "pending",
            }
            self._cleanup_pending_alerts_locked()

    def mark_alert_resolved(self, event_id, status="resolved"):
        with self._lock:
            item = self._pending_alerts.get(str(event_id))
            if item:
                item["status"] = status

    def _cleanup_pending_alerts_locked(self, max_age=6 * 3600):
        now = time.time()
        stale = [k for k, v in self._pending_alerts.items() if now - v.get("created_at", now) > max_age]
        for k in stale:
            self._pending_alerts.pop(k, None)

    # ── Telegram API helpers ────────────────────────────────
    def _set_commands(self):
        commands = [
            {"command": "add", "description": "Register a face: /add <name> then send a photo"},
            {"command": "delete", "description": "Remove a registered face: /delete <name>"},
            {"command": "rename", "description": "Rename a face: /rename <old> | <new>"},
            {"command": "list", "description": "List registered faces"},
            {"command": "confirm", "description": "Confirm a pending delete"},
            {"command": "cancel", "description": "Cancel a pending action"},
            {"command": "help", "description": "Show help"},
        ]
        try:
            self._session.post(f"{API_URL}/setMyCommands", json={"commands": commands}, timeout=10)
        except Exception as e:
            print(f"[TELEGRAM BOT] ⚠ Could not set command menu: {self._safe_error(e)}")

    def _skip_backlog(self):
        try:
            response = self._session.get(
                f"{API_URL}/getUpdates",
                params={"offset": -1, "timeout": 0, "allowed_updates": '["message","callback_query"]'},
                timeout=10,
            )
            data = response.json()
            updates = data.get("result") or []
            if updates:
                self._offset = updates[-1]["update_id"] + 1
        except Exception as e:
            print(f"[TELEGRAM BOT] ⚠ Could not drain old updates: {self._safe_error(e)}")

    def _get_updates(self):
        params = {
            "timeout": self.poll_timeout,
            "allowed_updates": '["message","callback_query"]',
        }
        if self._offset is not None:
            params["offset"] = self._offset
        try:
            response = self._session.get(f"{API_URL}/getUpdates", params=params, timeout=self.poll_timeout + 10)
        except Exception as e:
            raise RuntimeError(self._safe_error(e)) from None

        try:
            data = response.json()
        except Exception:
            raise RuntimeError(f"HTTP {response.status_code} (invalid JSON)") from None
        if not data.get("ok"):
            raise RuntimeError(data.get("description", "getUpdates failed"))

        updates = data.get("result") or []
        if updates:
            self._offset = updates[-1]["update_id"] + 1
        return updates

    @staticmethod
    def _safe_error(exc):
        text = str(exc)
        if TELEGRAM_BOT_TOKEN:
            text = text.replace(TELEGRAM_BOT_TOKEN, "<bot-token>")
        text = " ".join(text.split())
        return text[:200] + ("..." if len(text) > 200 else "")

    def _reply(self, chat_id, text):
        try:
            response = self._session.post(
                f"{API_URL}/sendMessage",
                json={"chat_id": chat_id, "text": text},
                timeout=15,
            )
            if response.status_code != 200:
                print(f"[TELEGRAM BOT] ✗ Reply failed: {response.text[:200]}")
                return False
            return True
        except Exception as e:
            print(f"[TELEGRAM BOT] ✗ Reply error: {self._safe_error(e)}")
            return False

    def _answer_callback(self, callback_query_id, text="", show_alert=False):
        try:
            self._session.post(
                f"{API_URL}/answerCallbackQuery",
                json={"callback_query_id": callback_query_id, "text": text, "show_alert": show_alert},
                timeout=10,
            )
        except Exception:
            pass

    def _edit_message_reply_markup(self, chat_id, message_id, reply_markup=None):
        try:
            payload = {"chat_id": chat_id, "message_id": message_id}
            if reply_markup is not None:
                import json as _json
                payload["reply_markup"] = _json.dumps(reply_markup)
            self._session.post(f"{API_URL}/editMessageReplyMarkup", json=payload, timeout=10)
        except Exception:
            pass

    def _download_photo(self, file_id):
        try:
            response = self._session.get(f"{API_URL}/getFile", params={"file_id": file_id}, timeout=15)
            data = response.json()
            if not data.get("ok"):
                return None
            file_path = data["result"]["file_path"]
            file_url = f"https://api.telegram.org/file/bot{TELEGRAM_BOT_TOKEN}/{file_path}"
            image = self._session.get(file_url, timeout=30)
            return image.content if image.status_code == 200 else None
        except Exception as e:
            print(f"[TELEGRAM BOT] ✗ Photo download error: {self._safe_error(e)}")
            return None

    # ── Polling loop ────────────────────────────────────────
    def _poll_loop(self):
        print("[TELEGRAM BOT] Listening for commands/callbacks (send /help in Telegram)")
        failures = 0
        while not self._stop.is_set():
            try:
                updates = self._get_updates()
                if failures:
                    print(f"[TELEGRAM BOT] ✓ Polling recovered after {failures} error(s)")
                    failures = 0
            except Exception as e:
                if self._stop.is_set():
                    break
                failures += 1
                if failures == 1 or failures % 20 == 0:
                    print(f"[TELEGRAM BOT] ⚠ Poll error ({failures}): {self._safe_error(e)}")
                self._stop.wait(min(3 * failures, 30))
                continue

            for update in updates:
                if self._stop.is_set():
                    break
                try:
                    self._handle_update(update)
                except Exception as e:
                    print(f"[TELEGRAM BOT] ✗ Failed to handle update: {e}")

    # ── Update handling ─────────────────────────────────────
    def _handle_update(self, update):
        if "callback_query" in update:
            self._handle_callback_query(update["callback_query"])
            return

        message = update.get("message") or update.get("edited_message")
        if not message:
            return

        chat_id = message.get("chat", {}).get("id")
        if chat_id is None:
            return
        is_admin = str(chat_id) == self.allowed_chat_id

        # ensure telegram user row exists for this owner
        try:
            from_user = message.get("from") or {}
            if from_user.get("id"):
                self.database.upsert_telegram_user(from_user.get("id"), from_user.get("username"))
        except Exception:
            pass

        text = (message.get("text") or "").strip()
        photo = message.get("photo")

        if photo:
            inline_name = None
            if text:
                first = text.split()[0].split("@")[0].lower()
                if first == "/add":
                    inline_name = text[len(text.split()[0]):].strip() or None
            self._handle_photo(chat_id, message, inline_name)
            return

        if text.startswith("/"):
            self._handle_command(chat_id, text, is_admin=is_admin)
            return

        pending = self._pending.get(str(chat_id))
        if pending and pending.get("action") == "add":
            self._reply(chat_id, f"Waiting for a photo to register '{pending['name']}'.\nSend the photo now, or /cancel.")
            return
        if pending and pending.get("action") == "name_alert":
            self._handle_alert_name_reply(chat_id, pending, text)
            return

        self._reply(chat_id, "Send /help to see the available commands.")

    # ── Callback handling (confirm-as-known flow) ───────────
    def _handle_callback_query(self, cq):
        cq_id = cq.get("id")
        from_user = cq.get("from") or {}
        message = cq.get("message") or {}
        chat_id = str((message.get("chat") or {}).get("id", ""))
        data = (cq.get("data") or "").strip()

        if chat_id != self.allowed_chat_id:
            self._answer_callback(cq_id, "Not authorized.", show_alert=True)
            return

        try:
            self.database.upsert_telegram_user(from_user.get("id"), from_user.get("username"))
        except Exception:
            pass

        if not data.startswith("ev:"):
            self._answer_callback(cq_id, "Unknown action.")
            return

        parts = data.split(":")
        if len(parts) != 3:
            self._answer_callback(cq_id, "Invalid action.")
            return
        _, event_id, action = parts
        event = self.database.get_intrusion_event(event_id)
        if not event:
            self._answer_callback(cq_id, "Event not found.", show_alert=True)
            return

        telegram_id = int(from_user.get("id") or 0)

        if action == "known":
            self._pending[str(chat_id)] = {"action": "name_alert", "event_id": event_id, "telegram_id": telegram_id}
            self.database.record_event_review(event_id, telegram_id, "add_person", note="telegram_confirm_known_prompt")
            self._answer_callback(cq_id, "Reply with the person's name.")
            self._reply(chat_id, f"Who is this person for event {event_id[:8]}?\nReply with their name (or /cancel).")
            return

        if action == "ignore":
            self.database.mark_event_ignored(event_id)
            self.database.record_event_review(event_id, telegram_id, "ignore")
            self.mark_alert_resolved(event_id, "ignored")
            self._answer_callback(cq_id, "Marked as ignored.")
            self._edit_message_reply_markup(chat_id, message.get("message_id"), reply_markup={"inline_keyboard": []})
            self._reply(chat_id, f"Event {event_id[:8]} marked as ignored. I won't treat this visit as a new stranger alert.")
            return

        if action == "stranger":
            self.database.record_event_review(event_id, telegram_id, "still_stranger")
            self.database.update_intrusion_event(event_id, recognition_status="unknown", status="open")
            self.mark_alert_resolved(event_id, "still_stranger")
            self._answer_callback(cq_id, "Marked as still a stranger.")
            self._reply(chat_id, f"Event {event_id[:8]} marked as still a stranger.")
            return

        self._answer_callback(cq_id, "Unknown action.")

    def _handle_alert_name_reply(self, chat_id, pending, name_text):
        event_id = pending.get("event_id")
        name = (name_text or "").strip()
        if not name:
            self._reply(chat_id, "Please send a name, or /cancel.")
            return

        with self._lock:
            alert_ctx = self._pending_alerts.get(str(event_id), {}).copy()

        event = self.database.get_intrusion_event(event_id)
        if not event:
            self._pending.pop(str(chat_id), None)
            self._reply(chat_id, "That event no longer exists. Please wait for a new alert.")
            return

        # If person exists, add embedding to them; else create new person
        matches = self.database.find_visitors_by_name(name)
        person_id = matches[0]["id"] if matches else None

        embedding = alert_ctx.get("embedding")
        face_crop_bytes = alert_ctx.get("face_crop_bytes")

        if embedding is None and not face_crop_bytes:
            self._pending.pop(str(chat_id), None)
            self._reply(chat_id, "I don't have a usable face crop for that alert. Use /add <name> and send a clear photo.")
            return

        # If we have crop bytes but no embedding, compute embedding now
        if embedding is None and face_crop_bytes:
            emb, err = self._embedding_from_image_bytes(face_crop_bytes)
            if emb is None:
                self._pending.pop(str(chat_id), None)
                self._reply(chat_id, f"Could not enroll from alert image: {err}")
                return
            embedding = emb

        if person_id:
            result = self.database.add_embedding_for_person(person_id, embedding, image_bytes=face_crop_bytes)
            if not result:
                self._reply(chat_id, f"Failed to add embedding to '{name}'. Check server log.")
                return
            action = "updated"
        else:
            result = self.database.add_visitor(name, embedding, image_bytes=face_crop_bytes)
            if not result:
                self._reply(chat_id, f"Failed to register '{name}'. Check server log.")
                return
            person_id = result.get("id")
            action = "registered"

        if action == "registered" and person_id:
            self._set_visitor_owner(person_id, chat_id)

        self.database.mark_event_known(event_id, person_id, recognition_status="known")
        telegram_id = pending.get("telegram_id")
        if not telegram_id:
            try:
                telegram_id = int(self.allowed_chat_id)
            except Exception:
                telegram_id = 0
        self.database.record_event_review(event_id, telegram_id, "known_person", known_person_id=person_id, note=f"name={name}")

        self._pending.pop(str(chat_id), None)
        self.mark_alert_resolved(event_id, "known")
        self._notify_change()
        self._reply(chat_id, f"✅ {action.capitalize()} '{name}'. This event is marked known and future matches won't be treated as strangers.")

    def _embedding_from_image_bytes(self, image_bytes):
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return None, "Could not decode image."
        detections, _ = self.detector.detect(frame)
        if not detections:
            # try full image as face crop (it may already be a crop)
            face_crop, aligned_112, quality_ok, reason = self.recognizer.preprocess_face(frame, (0, 0, frame.shape[1], frame.shape[0]), None)
        else:
            largest = max(detections, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
            face_crop, aligned_112, quality_ok, reason = self.recognizer.preprocess_face(frame, largest["bbox"], largest.get("landmarks"))
        if face_crop is None or face_crop.size == 0:
            return None, "Could not crop face."
        if not quality_ok:
            return None, f"Low quality face: {reason}"
        embedding, _ = self.recognizer.get_embedding(face_crop, aligned_112)
        if embedding is None:
            return None, "Could not extract embedding."
        return embedding, None

    # ── Commands ────────────────────────────────────────────
    def _handle_command(self, chat_id, text, is_admin=True):
        parts = text.split()
        command = parts[0].split("@")[0].lower()
        args = text[len(parts[0]):].strip()
        key = str(chat_id)

        if command in ("/start", "/help"):
            self._reply(chat_id, HELP_TEXT)
        elif command == "/list":
            self._reply(chat_id, self._format_visitor_list())
        elif command == "/add":
            if not args:
                self._reply(chat_id, "Usage: /add <name>\nExample: /add Alice\nThen send a clear photo of Alice's face.")
                return
            self._pending[key] = {"action": "add", "name": args}
            self._reply(chat_id, f"Now send a clear, front-facing photo to register '{args}'.\nSend /cancel to abort.")
        elif command == "/delete":
            if not args:
                self._reply(chat_id, "Usage: /delete <name>\nExample: /delete Alice")
                return
            matches = self.database.find_visitors_by_name(args)
            if not matches:
                self._reply(chat_id, f"No registered face named '{args}'.")
                return
            if not all(self._can_manage_visitor(m["id"], chat_id, is_admin) for m in matches):
                self._reply(chat_id, "You can only delete faces that you added.")
                return
            self._pending[key] = {"action": "delete", "name": args}
            self._reply(chat_id, f"Delete '{args}' ({len(matches)} record(s))?\nReply /confirm to delete, or /cancel to keep it.")
        elif command == "/confirm":
            pending = self._pending.pop(key, None)
            if not pending or pending.get("action") != "delete":
                self._reply(chat_id, "Nothing to confirm. Use /delete <name> first.")
                return
            _, message = self.delete_face(pending["name"], requester_chat_id=chat_id)
            self._reply(chat_id, message)
        elif command == "/cancel":
            if self._pending.pop(key, None):
                self._reply(chat_id, "Cancelled.")
            else:
                self._reply(chat_id, "Nothing to cancel.")
        elif command == "/rename":
            if "|" not in args:
                self._reply(chat_id, "Usage: /rename <old name> | <new name>\nExample: /rename Alice | Alicia")
                return
            old_name, new_name = (part.strip() for part in args.split("|", 1))
            if not old_name or not new_name:
                self._reply(chat_id, "Both the old and the new name are required.")
                return
            _, message = self.rename_face(old_name, new_name, requester_chat_id=chat_id)
            self._reply(chat_id, message)
        else:
            self._reply(chat_id, f"Unknown command '{command}'.\n\n{HELP_TEXT}")

    def _handle_photo(self, chat_id, message, inline_name=None):
        key = str(chat_id)
        name = inline_name
        if not name:
            pending = self._pending.get(key)
            if pending and pending.get("action") == "add":
                name = pending["name"]
        if not name:
            self._reply(chat_id, "To register a face, send /add <name> first, then send the photo.\nYou can also caption the photo with /add <name>.")
            return
        self._pending.pop(key, None)
        photos = message.get("photo") or []
        file_id = photos[-1].get("file_id") if photos else None
        if not file_id:
            self._reply(chat_id, "Could not read that photo. Please send it again.")
            return
        self._reply(chat_id, f"Processing photo for '{name}'...")
        image_bytes = self._download_photo(file_id)
        if not image_bytes:
            self._reply(chat_id, "Could not download the photo from Telegram. Try again.")
            return
        _, message_text = self.register_face(name, image_bytes, owner_chat_id=chat_id)
        self._reply(chat_id, message_text)

    def _format_visitor_list(self):
        if self.database.is_connected:
            visitors = self.database.get_all_visitors()
            names = {str(v.get("name", "")).strip() for v in visitors if v.get("name")}
        else:
            names = {str(v.get("name", "")).strip() for v in self.database.known_visitors if v.get("name")}
        if not names:
            return "No registered faces yet.\nUse /add <name> to register one."
        ordered = sorted(names)
        shown = ordered[:100]
        lines = [f"Registered faces ({len(ordered)}):"]
        for name in shown:
            lines.append(f"• {name}")
        if len(ordered) > len(shown):
            lines.append(f"... and {len(ordered) - len(shown)} more")
        return "\n".join(lines)

    def _notify_change(self):
        if not self.on_change:
            return
        try:
            self.on_change()
        except Exception as e:
            print(f"[TELEGRAM BOT] ⚠ on_change callback failed: {e}")

    # ── Visitor ownership (who added which face) ────────────
    def _load_owner_map(self):
        try:
            with open(self._owner_file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_owner_map(self, owners):
        try:
            os.makedirs(os.path.dirname(self._owner_file), exist_ok=True)
            tmp_path = self._owner_file + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(owners, handle, indent=2)
            os.replace(tmp_path, self._owner_file)
        except Exception as e:
            print(f"[TELEGRAM BOT] ⚠ Could not save visitor owners: {e}")

    def _set_visitor_owner(self, person_id, chat_id):
        if not person_id or chat_id is None:
            return
        with self._owner_lock:
            owners = self._load_owner_map()
            owners[str(person_id)] = str(chat_id)
            self._save_owner_map(owners)

    def _clear_visitor_owners(self, person_ids):
        with self._owner_lock:
            owners = self._load_owner_map()
            changed = False
            for person_id in person_ids:
                if owners.pop(str(person_id), None) is not None:
                    changed = True
            if changed:
                self._save_owner_map(owners)

    def _can_manage_visitor(self, person_id, chat_id, is_admin):
        if is_admin or chat_id is None:
            return True
        with self._owner_lock:
            owners = self._load_owner_map()
        return owners.get(str(person_id)) == str(chat_id)

    # ── Core actions (also used by web/admin) ───────────────
    def register_face(self, name, image_bytes, owner_chat_id=None):
        name = (name or "").strip()
        if not name:
            return False, "Name is required."
        if not image_bytes:
            return False, "No photo received."
        if self.database.find_visitors_by_name(name):
            return False, f"'{name}' is already registered.\nUse /delete {name} first, or choose another name."

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            return False, "Could not read that image. Send it as a photo, not a file."

        detections, _ = self.detector.detect(frame)
        if not detections:
            return False, "No face detected. Send a clear, front-facing photo."

        largest = max(detections, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        face_crop, aligned_112, quality_ok, quality_reason = self.recognizer.preprocess_face(
            frame, largest["bbox"], largest.get("landmarks")
        )
        if face_crop is None or face_crop.size == 0:
            return False, "Could not crop the detected face. Try another photo."
        if not quality_ok:
            return False, f"Face quality too low: {quality_reason}. Send a clearer, front-facing photo."

        embedding, _ = self.recognizer.get_embedding(face_crop, aligned_112)
        if embedding is None:
            return False, "Could not extract face features from that photo."

        encoded, img_buffer = cv2.imencode(".jpg", face_crop)
        img_bytes = img_buffer.tobytes() if encoded else None

        person_id = None
        if self.database.is_connected:
            result = self.database.add_visitor(name, embedding, img_bytes)
            if not result:
                return False, "Database save failed. Check the server log."
            person_id = result.get("id")
        else:
            person_id = len(self.database.known_visitors) + 1
            self.database.known_visitors.append(
                {"id": person_id, "name": name, "embedding": embedding, "image_url": "", "created_at": ""}
            )

        if owner_chat_id is not None:
            self._set_visitor_owner(person_id, owner_chat_id)

        self._notify_change()
        return True, f"Registered '{name}'.\nThe face is now recognised on the camera."

    def _resolve_requester(self, requester_chat_id):
        if requester_chat_id is None:
            return None, True
        requester = str(requester_chat_id)
        return requester, requester == self.allowed_chat_id

    def delete_face(self, name, requester_chat_id=None):
        name = (name or "").strip()
        if not name:
            return False, "Name is required."
        requester, is_admin = self._resolve_requester(requester_chat_id)
        matches = self.database.find_visitors_by_name(name)
        if not matches:
            return False, f"No registered face named '{name}'."
        if not all(self._can_manage_visitor(m["id"], requester, is_admin) for m in matches):
            return False, "You can only delete faces that you added."
        ok, count = self.database.delete_visitor_by_name(name)
        if not ok:
            return False, f"Could not delete '{name}'. Check the server log."
        self._clear_visitor_owners([m["id"] for m in matches])
        self._notify_change()
        return True, f"Deleted '{name}' ({count} record(s)) and its stored photo."

    def rename_face(self, old_name, new_name, requester_chat_id=None):
        old_name = (old_name or "").strip()
        new_name = (new_name or "").strip()
        if not old_name or not new_name:
            return False, "Both the old and the new name are required."
        if old_name.casefold() == new_name.casefold():
            return False, "The new name is the same as the old name."
        requester, is_admin = self._resolve_requester(requester_chat_id)
        matches = self.database.find_visitors_by_name(old_name)
        if not matches:
            return False, f"No registered face named '{old_name}'."
        if not all(self._can_manage_visitor(m["id"], requester, is_admin) for m in matches):
            return False, "You can only rename faces that you added."
        if self.database.find_visitors_by_name(new_name):
            return False, f"'{new_name}' is already registered. Choose another name."
        ok, count = self.database.rename_visitor(old_name, new_name)
        if not ok:
            return False, f"Could not rename '{old_name}'. Check the server log."
        self._notify_change()
        return True, f"Renamed '{old_name}' to '{new_name}' ({count} record(s))."