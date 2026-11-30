# ============================================
#  DATABASE MODULE - Supabase Operations (v2)
#  EYEONCAM - Smart Surveillance System
# ============================================

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
from supabase import Client, create_client

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.supabase_config import (  # noqa: E402
    DEFAULT_CAMERA_NAME,
    OWNER_ID,
    STORAGE_BUCKET,
    SUPABASE_KEY,
    SUPABASE_URL,
)

MODEL_NAME = "arcface_resnetv2_50_1024"


class Database:
    """Supabase database operations for EYEONCAM v2 schema."""

    def __init__(self):
        self.client: Client | None = None
        self.known_visitors = []  # cache: {id,name,embedding(s),image_url,created_at}
        self._connected = False
        self.owner_id = OWNER_ID
        self.camera_id = None
        self.camera_name = DEFAULT_CAMERA_NAME

    # ── Connection / bootstrap ──────────────────────────────
    def connect(self):
        """Initialize Supabase client and bootstrap owner/camera."""
        try:
            if (
                not SUPABASE_URL
                or not SUPABASE_KEY
                or "YOUR_PROJECT_ID" in SUPABASE_URL
                or "YOUR_SUPABASE_ANON_KEY_HERE" in SUPABASE_KEY
            ):
                print("[DB] ⚠ Supabase not configured - running in OFFLINE mode")
                self._connected = False
                return False

            self.client = create_client(SUPABASE_URL, SUPABASE_KEY)

            # Validate schema access (v2 table)
            self.client.table("known_person").select("id").limit(1).execute()

            self._connected = True
            print("[DB] ✓ Connected to Supabase")
            self._bootstrap_owner_camera()
            self.load_known_visitors()
            return True
        except Exception as e:
            print(f"[DB] ✗ Connection failed: {e}")
            self._connected = False
            self.client = None
            return False

    @property
    def is_connected(self):
        return self._connected

    def _bootstrap_owner_camera(self):
        """Resolve owner and ensure a default camera exists."""
        if not self._connected:
            return

        # Resolve owner_id: configured -> first auth user (service role)
        if not self.owner_id:
            try:
                users = self.client.auth.admin.list_users()
                if users:
                    self.owner_id = users[0].id
                    print(f"[DB] ✓ Auto-detected owner_id: {self.owner_id}")
            except Exception as e:
                print(f"[DB] ⚠ Could not auto-detect owner: {e}")

        if not self.owner_id:
            print("[DB] ⚠ No OWNER_ID configured; set EYEONCAM_OWNER_ID")
            return

        try:
            cam = (
                self.client.table("cameras")
                .select("id,name")
                .eq("owner_id", self.owner_id)
                .eq("name", self.camera_name)
                .limit(1)
                .execute()
                .data
            )
            if cam:
                self.camera_id = cam[0]["id"]
            else:
                created = (
                    self.client.table("cameras")
                    .insert({"owner_id": self.owner_id, "name": self.camera_name})
                    .execute()
                    .data
                )
                if created:
                    self.camera_id = created[0]["id"]
                    print(f"[DB] ✓ Created default camera: {self.camera_name}")
            if self.camera_id:
                print(f"[DB] ✓ Camera ready: {self.camera_name} ({self.camera_id})")
        except Exception as e:
            print(f"[DB] ⚠ Camera bootstrap failed: {e}")

    # ── Embedding helpers ───────────────────────────────────
    @staticmethod
    def _parse_embedding(raw):
        if raw is None:
            return None
        if isinstance(raw, str):
            raw = raw.strip()
            if raw.startswith("[") and raw.endswith("]"):
                try:
                    raw = json.loads(raw)
                except Exception:
                    # pgvector sometimes returns [1,2,3] as text; json loads fine
                    pass
        try:
            arr = np.array(raw, dtype=np.float32)
            if arr.ndim == 1 and arr.size > 0:
                return arr
        except Exception:
            return None
        return None

    @staticmethod
    def _embedding_to_db(embedding):
        if embedding is None:
            return None
        arr = np.array(embedding, dtype=np.float32).reshape(-1)
        # pgvector accepts "[1,2,3]" text format
        return "[" + ",".join(f"{float(x):.8f}" for x in arr.tolist()) + "]"

    # ── Known visitors / persons ────────────────────────────
    def load_known_visitors(self):
        """Load known persons and all their embeddings into cache."""
        if not self._connected or not self.owner_id:
            return []

        try:
            try:
                people = (
                    self.client.table("known_person")
                    .select("id,known_person_name,image_url,created_at")
                    .eq("owner_id", self.owner_id)
                    .order("created_at", desc=False)
                    .execute()
                    .data
                    or []
                )
            except Exception:
                people = (
                    self.client.table("known_person")
                    .select("id,known_person_name,created_at")
                    .eq("owner_id", self.owner_id)
                    .order("created_at", desc=False)
                    .execute()
                    .data
                    or []
                )
                for p in people:
                    p.setdefault("image_url", "")
            person_ids = [p["id"] for p in people]
            emb_rows = []
            if person_ids:
                try:
                    emb_rows = (
                        self.client.table("visitor_face_embeddings")
                        .select("id,visitor_id,embedding,model_name,image_url,created_at")
                        .eq("owner_id", self.owner_id)
                        .in_("visitor_id", person_ids)
                        .execute()
                        .data
                        or []
                    )
                except Exception:
                    emb_rows = (
                        self.client.table("visitor_face_embeddings")
                        .select("id,visitor_id,embedding,model_name,created_at")
                        .eq("owner_id", self.owner_id)
                        .in_("visitor_id", person_ids)
                        .execute()
                        .data
                        or []
                    )

            embs_by_person = {}
            for row in emb_rows:
                emb = self._parse_embedding(row.get("embedding"))
                if emb is None:
                    continue
                embs_by_person.setdefault(row["visitor_id"], []).append(emb)

            self.known_visitors = []
            for p in people:
                pid = p["id"]
                plist = embs_by_person.get(pid, [])
                # FaceRecognizer supports single vector or 2D array/list
                embedding = None
                if len(plist) == 1:
                    embedding = plist[0]
                elif len(plist) > 1:
                    embedding = np.stack(plist).astype(np.float32)
                self.known_visitors.append(
                    {
                        "id": pid,
                        "name": p.get("known_person_name", ""),
                        "embedding": embedding,
                        "image_url": p.get("image_url", "") or "",
                        "created_at": p.get("created_at", "") or "",
                    }
                )

            print(f"[DB] ✓ Loaded {len(self.known_visitors)} known persons")
            return self.known_visitors
        except Exception as e:
            print(f"[DB] ✗ Failed to load known persons: {e}")
            return []

    def get_all_visitors(self):
        """Return known persons without embeddings."""
        if not self._connected or not self.owner_id:
            return []
        try:
            try:
                rows = (
                    self.client.table("known_person")
                    .select("id,known_person_name,image_url,created_at")
                    .eq("owner_id", self.owner_id)
                    .order("created_at", desc=True)
                    .execute()
                    .data
                    or []
                )
            except Exception:
                rows = (
                    self.client.table("known_person")
                    .select("id,known_person_name,created_at")
                    .eq("owner_id", self.owner_id)
                    .order("created_at", desc=True)
                    .execute()
                    .data
                    or []
                )
            return [
                {
                    "id": r["id"],
                    "name": r.get("known_person_name", ""),
                    "image_url": r.get("image_url", "") or "",
                    "created_at": r.get("created_at", "") or "",
                }
                for r in rows
            ]
        except Exception as e:
            print(f"[DB] ✗ Failed to get visitors: {e}")
            return []

    def find_visitors_by_name(self, name: str):
        """Return known persons whose name matches case-insensitively."""
        target = (name or "").strip().casefold()
        if not target:
            return []
        if self._connected and self.owner_id:
            try:
                try:
                    rows = (
                        self.client.table("known_person")
                        .select("id,known_person_name,image_url,created_at")
                        .eq("owner_id", self.owner_id)
                        .execute()
                        .data
                        or []
                    )
                except Exception:
                    rows = (
                        self.client.table("known_person")
                        .select("id,known_person_name,created_at")
                        .eq("owner_id", self.owner_id)
                        .execute()
                        .data
                        or []
                    )
                return [
                    {
                        "id": r["id"],
                        "name": r.get("known_person_name", ""),
                        "image_url": r.get("image_url", "") or "",
                        "created_at": r.get("created_at", "") or "",
                    }
                    for r in rows
                    if str(r.get("known_person_name", "")).strip().casefold() == target
                ]
            except Exception as e:
                print(f"[DB] ✗ Failed to look up '{name}': {e}")

        return [
            v
            for v in self.known_visitors
            if str(v.get("name", "")).strip().casefold() == target
        ]

    def add_visitor(self, name: str, embedding: np.ndarray, image_bytes: bytes = None):
        """Create a known person and store one face embedding."""
        if not self._connected or not self.owner_id:
            print("[DB] ✗ Not connected - cannot add visitor")
            return None
        name = (name or "").strip()
        if not name or embedding is None:
            return None

        try:
            image_url = ""
            if image_bytes:
                image_url = self._upload_face_image(name, image_bytes)

            person_payload = {
                "owner_id": self.owner_id,
                "known_person_name": name,
                "image_url": image_url,
            }
            try:
                person = self.client.table("known_person").insert(person_payload).execute().data
            except Exception:
                person_payload.pop("image_url", None)
                person = self.client.table("known_person").insert(person_payload).execute().data
            if not person:
                return None
            person = person[0]

            emb_payload = {
                "owner_id": self.owner_id,
                "visitor_id": person["id"],
                "embedding": self._embedding_to_db(embedding),
                "model_name": MODEL_NAME,
                "image_url": image_url,
            }
            try:
                self.client.table("visitor_face_embeddings").insert(emb_payload).execute()
            except Exception as e:
                if "image_url" in str(e):
                    emb_payload.pop("image_url", None)
                    self.client.table("visitor_face_embeddings").insert(emb_payload).execute()
                else:
                    raise

            self.load_known_visitors()
            print(f"[DB] ✓ Added known person: {name}")
            return {
                "id": person["id"],
                "name": name,
                "image_url": image_url,
                "created_at": person.get("created_at", ""),
            }
        except Exception as e:
            print(f"[DB] ✗ Failed to add visitor: {e}")
            return None

    def add_embedding_for_person(self, person_id, embedding: np.ndarray, image_bytes: bytes = None, image_url: str = None):
        """Add an extra embedding to an existing known person."""
        if not self._connected or not self.owner_id or not person_id or embedding is None:
            return None
        try:
            if image_bytes and not image_url:
                # get person name for filename
                person = self.get_person(person_id)
                pname = person.get("name") if person else "person"
                image_url = self._upload_face_image(pname, image_bytes)
            emb_payload = {
                "owner_id": self.owner_id,
                "visitor_id": person_id,
                "embedding": self._embedding_to_db(embedding),
                "model_name": MODEL_NAME,
                "image_url": image_url or "",
            }
            try:
                row = self.client.table("visitor_face_embeddings").insert(emb_payload).execute().data
            except Exception as e:
                if "image_url" in str(e):
                    emb_payload.pop("image_url", None)
                    row = self.client.table("visitor_face_embeddings").insert(emb_payload).execute().data
                else:
                    raise
            self.load_known_visitors()
            return row[0] if row else None
        except Exception as e:
            print(f"[DB] ✗ Failed to add embedding: {e}")
            return None

    def get_person(self, person_id):
        if not self._connected or not self.owner_id or not person_id:
            return None
        try:
            try:
                rows = (
                    self.client.table("known_person")
                    .select("id,known_person_name,image_url,created_at")
                    .eq("owner_id", self.owner_id)
                    .eq("id", person_id)
                    .limit(1)
                    .execute()
                    .data
                    or []
                )
            except Exception:
                rows = (
                    self.client.table("known_person")
                    .select("id,known_person_name,created_at")
                    .eq("owner_id", self.owner_id)
                    .eq("id", person_id)
                    .limit(1)
                    .execute()
                    .data
                    or []
                )
            if not rows:
                return None
            r = rows[0]
            return {
                "id": r["id"],
                "name": r.get("known_person_name", ""),
                "image_url": r.get("image_url", "") or "",
                "created_at": r.get("created_at", "") or "",
            }
        except Exception:
            return None

    def rename_visitor(self, old_name: str, new_name: str):
        """Rename every known person matching old_name."""
        new_name = (new_name or "").strip()
        if not new_name:
            return False, 0
        matches = self.find_visitors_by_name(old_name)
        if not matches:
            return False, 0

        if not self._connected or not self.owner_id:
            target = old_name.strip().casefold()
            count = 0
            for v in self.known_visitors:
                if str(v.get("name", "")).strip().casefold() == target:
                    v["name"] = new_name
                    count += 1
            return count > 0, count

        count = 0
        try:
            for row in matches:
                self.client.table("known_person").update(
                    {"known_person_name": new_name}
                ).eq("owner_id", self.owner_id).eq("id", row["id"]).execute()
                count += 1
            self.load_known_visitors()
            return True, count
        except Exception as e:
            print(f"[DB] ✗ Failed to rename: {e}")
            return False, count

    def delete_visitor_by_name(self, name: str):
        """Delete matching known persons and their stored face images."""
        matches = self.find_visitors_by_name(name)
        if not matches:
            return False, 0

        if not self._connected or not self.owner_id:
            target = name.strip().casefold()
            before = len(self.known_visitors)
            self.known_visitors = [
                v
                for v in self.known_visitors
                if str(v.get("name", "")).strip().casefold() != target
            ]
            count = before - len(self.known_visitors)
            return count > 0, count

        count = 0
        try:
            for row in matches:
                self._delete_person_by_id(row["id"])
                count += 1
            self.load_known_visitors()
            return True, count
        except Exception as e:
            print(f"[DB] ✗ Failed to delete '{name}': {e}")
            return False, count

    def remove_visitor(self, visitor_id):
        """Remove a known person by ID."""
        if not self._connected or not self.owner_id:
            return False
        try:
            self._delete_person_by_id(visitor_id)
            self.load_known_visitors()
            return True
        except Exception as e:
            print(f"[DB] ✗ Failed to remove visitor: {e}")
            return False

    def _delete_person_by_id(self, person_id):
        # collect image paths from person and embeddings
        paths = []
        try:
            person = self.get_person(person_id)
            if person and person.get("image_url"):
                p = self._storage_path_from_url(person["image_url"])
                if p:
                    paths.append(p)
        except Exception:
            pass
        try:
            try:
                emb_rows = (
                    self.client.table("visitor_face_embeddings")
                    .select("image_url")
                    .eq("owner_id", self.owner_id)
                    .eq("visitor_id", person_id)
                    .execute()
                    .data
                    or []
                )
            except Exception:
                emb_rows = []
            for r in emb_rows:
                p = self._storage_path_from_url(r.get("image_url"))
                if p:
                    paths.append(p)
        except Exception:
            pass

        self.client.table("known_person").delete().eq("owner_id", self.owner_id).eq(
            "id", person_id
        ).execute()

        if paths:
            # dedupe
            uniq = list(dict.fromkeys(paths))
            try:
                self.client.storage.from_(STORAGE_BUCKET).remove(uniq)
            except Exception as e:
                print(f"[DB] ⚠ Could not delete {len(uniq)} stored image(s): {e}")

    # ── Storage helpers ─────────────────────────────────────
    def _upload_face_image(self, name, image_bytes, prefix="faces"):
        filename = f"{prefix}/{self._safe_name(name)}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        self.client.storage.from_(STORAGE_BUCKET).upload(
            filename, image_bytes, {"content-type": "image/jpeg", "upsert": "true"}
        )
        return self.client.storage.from_(STORAGE_BUCKET).get_public_url(filename)

    @staticmethod
    def _safe_name(name):
        return "".join(ch.lower() if ch.isalnum() else "_" for ch in (name or "face")).strip("_") or "face"

    @staticmethod
    def _storage_path_from_url(url: str):
        if not url:
            return None
        marker = f"/storage/v1/object/public/{STORAGE_BUCKET}/"
        if marker in url:
            return url.split(marker, 1)[1].split("?", 1)[0]
        return None

    # ── Intrusion events / visit tracking ───────────────────
    def get_or_create_default_camera(self):
        if self.camera_id:
            return self.camera_id
        self._bootstrap_owner_camera()
        return self.camera_id

    def find_open_event_for_tracking(self, tracking_key, max_age_seconds=90):
        if not self._connected or not self.owner_id or not tracking_key:
            return None
        try:
            rows = (
                self.client.table("intrusion_events")
                .select("*")
                .eq("user_id", self.owner_id)
                .eq("tracking_key", tracking_key)
                .in_("status", ["open", "pending_review"])
                .order("last_detected_at", desc=True)
                .limit(1)
                .execute()
                .data
                or []
            )
            if not rows:
                return None
            row = rows[0]
            last = row.get("last_detected_at")
            if last:
                try:
                    last_dt = datetime.fromisoformat(str(last).replace("Z", "+00:00"))
                    age = (datetime.now(timezone.utc) - last_dt).total_seconds()
                    if age > max_age_seconds:
                        return None
                except Exception:
                    pass
            return row
        except Exception as e:
            print(f"[DB] ⚠ find_open_event_for_tracking: {e}")
            return None

    def create_intrusion_event(self, *, tracking_key, known_person_id, recognition_status, confidence, image_bytes=None, status="open"):
        if not self._connected or not self.owner_id:
            return None
        camera_id = self.get_or_create_default_camera()
        if not camera_id:
            return None

        now = datetime.now(timezone.utc).isoformat()
        image_path = ""
        if image_bytes:
            try:
                image_path = self._upload_face_image(
                    "stranger" if not known_person_id else "known",
                    image_bytes,
                    prefix="events",
                )
            except Exception as e:
                print(f"[DB] ⚠ Event image upload failed: {e}")

        data = {
            "user_id": self.owner_id,
            "camera_id": camera_id,
            "tracking_key": tracking_key,
            "known_person_id": known_person_id,
            "recognition_status": recognition_status,
            "confidence": float(confidence) if confidence is not None else None,
            "image_path": image_path or None,
            "first_detected_at": now,
            "last_detected_at": now,
            "status": status,
        }
        try:
            rows = self.client.table("intrusion_events").insert(data).execute().data or []
            return rows[0] if rows else None
        except Exception as e:
            print(f"[DB] ✗ Failed to create intrusion event: {e}")
            return None

    def update_intrusion_event(self, event_id, **fields):
        if not self._connected or not self.owner_id or not event_id:
            return None
        fields = {k: v for k, v in fields.items() if v is not None or k in {"known_person_id", "image_path", "telegram_photo_sent_at", "telegram_followup_claimed_at", "telegram_followup_sent_at"}}
        if not fields:
            return self.get_intrusion_event(event_id)
        try:
            rows = (
                self.client.table("intrusion_events")
                .update(fields)
                .eq("user_id", self.owner_id)
                .eq("event_id", event_id)
                .execute()
                .data
                or []
            )
            return rows[0] if rows else self.get_intrusion_event(event_id)
        except Exception as e:
            print(f"[DB] ✗ Failed to update event {event_id}: {e}")
            return None

    def touch_intrusion_event(self, event_id, confidence=None, known_person_id=None, recognition_status=None, status=None):
        now = datetime.now(timezone.utc).isoformat()
        fields = {"last_detected_at": now}
        if confidence is not None:
            fields["confidence"] = float(confidence)
        if known_person_id is not None or recognition_status == "unknown":
            fields["known_person_id"] = known_person_id
        if recognition_status is not None:
            fields["recognition_status"] = recognition_status
        if status is not None:
            fields["status"] = status
        return self.update_intrusion_event(event_id, **fields)

    def get_intrusion_event(self, event_id):
        if not self._connected or not self.owner_id or not event_id:
            return None
        try:
            rows = (
                self.client.table("intrusion_events")
                .select("*")
                .eq("user_id", self.owner_id)
                .eq("event_id", event_id)
                .limit(1)
                .execute()
                .data
                or []
            )
            return rows[0] if rows else None
        except Exception:
            return None

    def mark_event_known(self, event_id, person_id, recognition_status="known"):
        return self.update_intrusion_event(
            event_id,
            known_person_id=person_id,
            recognition_status=recognition_status,
            status="known",
        )

    def mark_event_ignored(self, event_id):
        return self.update_intrusion_event(
            event_id,
            recognition_status="ignored",
            status="ignored",
        )

    # ── Telegram v2 helpers ─────────────────────────────────
    def get_telegram_user(self, telegram_id=None):
        if not self._connected or not self.owner_id:
            return None
        try:
            q = self.client.table("telegram_users").select("*").eq("user_id", self.owner_id)
            if telegram_id is not None:
                q = q.eq("telegram_id", int(telegram_id))
            rows = q.limit(1).execute().data or []
            return rows[0] if rows else None
        except Exception:
            return None

    def upsert_telegram_user(self, telegram_id, username=None):
        if not self._connected or not self.owner_id or telegram_id is None:
            return None
        data = {
            "telegram_id": int(telegram_id),
            "user_id": self.owner_id,
            "username": username,
        }
        try:
            rows = (
                self.client.table("telegram_users")
                .upsert(data, on_conflict="telegram_id")
                .execute()
                .data
                or []
            )
            return rows[0] if rows else data
        except Exception as e:
            print(f"[DB] ⚠ upsert_telegram_user: {e}")
            return None

    def create_telegram_alert(self, event_id, telegram_id, message_id, kind="stranger_alert"):
        if not self._connected or not self.owner_id:
            return None
        try:
            data = {
                "event_id": event_id,
                "user_id": self.owner_id,
                "telegram_id": int(telegram_id),
                "message_id": int(message_id),
                "kind": kind,
            }
            rows = self.client.table("telegram_alerts").insert(data).execute().data or []
            return rows[0] if rows else None
        except Exception as e:
            print(f"[DB] ⚠ create_telegram_alert: {e}")
            return None

    def record_event_review(self, event_id, telegram_id, action, known_person_id=None, note=None):
        if not self._connected or not self.owner_id:
            return None
        try:
            data = {
                "event_id": event_id,
                "user_id": self.owner_id,
                "telegram_id": int(telegram_id),
                "action": action,
                "known_person_id": known_person_id,
                "note": note,
            }
            rows = self.client.table("event_reviews").insert(data).execute().data or []
            return rows[0] if rows else None
        except Exception as e:
            print(f"[DB] ⚠ record_event_review: {e}")
            return None

    # ── Legacy compatibility ────────────────────────────────
    def log_detection(self, name: str, confidence: float, is_stranger: bool):
        """
        Legacy method kept for compatibility. Prefer visit-based
        intrusion_events via create/update_intrusion_event.
        """
        if not self._connected or not self.owner_id:
            return
        try:
            now = datetime.now(timezone.utc).isoformat()
            camera_id = self.get_or_create_default_camera()
            if not camera_id:
                return
            known_person_id = None
            if not is_stranger:
                matches = self.find_visitors_by_name(name)
                if matches:
                    known_person_id = matches[0]["id"]
            self.client.table("intrusion_events").insert(
                {
                    "user_id": self.owner_id,
                    "camera_id": camera_id,
                    "tracking_key": f"legacy:{name}:{now}",
                    "known_person_id": known_person_id,
                    "recognition_status": "unknown" if is_stranger else "known",
                    "confidence": float(confidence) if confidence is not None else None,
                    "image_path": None,
                    "first_detected_at": now,
                    "last_detected_at": now,
                    "status": "open" if is_stranger else "known",
                }
            ).execute()
        except Exception:
            pass
