# ============================================
#  EYEONCAM - Main Application
#  Face Recognition Doorbell Surveillance System
# ============================================

import base64
import threading
import time
import uuid
from datetime import datetime, timezone

import cv2
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from flask_socketio import SocketIO, emit

from backend.camera import Camera
from backend.database import Database
from backend.face_detector import FaceDetector
from backend.face_recognizer import FaceRecognizer
from backend.telegram_bot import TelegramBot
from backend.telegram_notifier import TelegramNotifier

# ── Flask App Setup ───────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = "eyeoncam-secret-key-2026"
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Initialize Components ─────────────────────
print("=" * 50)
print("  EYEONCAM - Smart Surveillance System")
print("  Initializing components...")
print("=" * 50)

camera = Camera(source=0, width=640, height=480)
detector = FaceDetector(backend="auto")
recognizer = FaceRecognizer(backend="auto")
database = Database()
telegram = TelegramNotifier()

database.connect()
telegram_bot = TelegramBot(detector, recognizer, database)

# ── Global State ──────────────────────────────
processing = False
latest_snapshot = None
active_visits = {}  # tracking_key -> visit state
visits_lock = threading.Lock()


# ── Helpers ───────────────────────────────────
def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _bbox_center(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, x2 - x1), max(1.0, y2 - y1))


def _match_tracking_key(bbox, now_ts, max_dist=90, max_age=3.0):
    """Simple centroid tracker for visit continuity."""
    cx, cy, bw, bh = _bbox_center(bbox)
    best_key = None
    best_dist = None
    stale = []
    for key, visit in active_visits.items():
        if now_ts - visit.get("last_seen_ts", 0) > max_age:
            stale.append(key)
            continue
        vx, vy = visit.get("center", (cx, cy))
        vw, vh = visit.get("size", (bw, bh))
        dist = ((cx - vx) ** 2 + (cy - vy) ** 2) ** 0.5
        size_ref = max(30.0, (bw + bh + vw + vh) / 4.0)
        if dist <= max(max_dist, size_ref * 0.8):
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_key = key
    for key in stale:
        active_visits.pop(key, None)
    if best_key is None:
        best_key = f"visit_{uuid.uuid4().hex[:12]}"
    active_visits[best_key] = {
        "center": (cx, cy),
        "size": (bw, bh),
        "last_seen_ts": now_ts,
        **active_visits.get(best_key, {}),
    }
    active_visits[best_key]["center"] = (cx, cy)
    active_visits[best_key]["size"] = (bw, bh)
    active_visits[best_key]["last_seen_ts"] = now_ts
    return best_key


def _ensure_visit_state(tracking_key):
    visit = active_visits.get(tracking_key)
    if visit is None:
        visit = {
            "event_id": None,
            "known_person_id": None,
            "known_name": None,
            "status": "open",
            "alert_sent": False,
            "last_alert_ts": 0.0,
        }
        active_visits[tracking_key] = visit
    return visit


# ── Routes ────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/visitors", methods=["GET"])
def get_visitors():
    return jsonify(database.get_all_visitors())


@app.route("/api/status", methods=["GET"])
def get_status():
    return jsonify(
        {
            "camera": camera.is_running,
            "detector": detector.backend,
            "recognizer": recognizer.backend,
            "database": database.is_connected,
            "telegram": telegram.is_enabled,
        }
    )


# ── Socket.IO Events ─────────────────────────
@socketio.on("connect")
def handle_connect():
    print(f"[SERVER] Client connected: {request.sid}")
    emit(
        "system_status",
        {
            "camera": camera.is_running,
            "detector": detector.backend,
            "recognizer": recognizer.backend,
            "database": database.is_connected,
            "telegram": telegram.is_enabled,
        },
    )


@socketio.on("disconnect")
def handle_disconnect():
    print(f"[SERVER] Client disconnected: {request.sid}")


@socketio.on("get_status")
def handle_get_status():
    emit(
        "system_status",
        {
            "camera": camera.is_running,
            "detector": detector.backend,
            "recognizer": recognizer.backend,
            "database": database.is_connected,
            "telegram": telegram.is_enabled,
        },
    )


@socketio.on("capture_snapshot")
def handle_snapshot():
    global latest_snapshot
    frame = camera.get_frame()
    if frame is not None:
        latest_snapshot = frame.copy()
        _, buffer = cv2.imencode(".jpg", frame)
        frame_b64 = base64.b64encode(buffer).decode("utf-8")
        emit("snapshot", {"frame": frame_b64})
    else:
        emit("snapshot", {"frame": None})


@socketio.on("register_visitor")
def handle_register(data):
    global latest_snapshot
    name = (data.get("name") or "").strip()
    if not name:
        emit("register_response", {"success": False, "error": "Name is required"})
        return

    frame = latest_snapshot if latest_snapshot is not None else camera.get_frame()
    if frame is None:
        emit("register_response", {"success": False, "error": "No camera frame"})
        return

    detections, _ = detector.detect(frame)
    if not detections:
        emit("register_response", {"success": False, "error": "No face detected"})
        return

    largest = max(detections, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
    face_crop, aligned_112, quality_ok, quality_reason = recognizer.preprocess_face(
        frame, largest["bbox"], largest.get("landmarks")
    )
    if face_crop is None:
        emit("register_response", {"success": False, "error": "Could not crop face"})
        return
    if not quality_ok:
        emit("register_response", {"success": False, "error": f"Low quality face: {quality_reason}"})
        return

    embedding, _ = recognizer.get_embedding(face_crop, aligned_112)
    if embedding is None:
        emit("register_response", {"success": False, "error": "Could not extract face features"})
        return

    _, img_buffer = cv2.imencode(".jpg", face_crop)
    img_bytes = img_buffer.tobytes()

    if database.is_connected:
        result = database.add_visitor(name, embedding, img_bytes)
        if result:
            emit("register_response", {"success": True, "name": name})
        else:
            emit("register_response", {"success": False, "error": "Database save failed"})
    else:
        database.known_visitors.append(
            {
                "id": len(database.known_visitors) + 1,
                "name": name,
                "embedding": embedding,
                "image_url": "",
                "created_at": datetime.now().isoformat(),
            }
        )
        emit("register_response", {"success": True, "name": name})


@socketio.on("test_telegram")
def handle_test_telegram():
    success = telegram.send_test_message()
    emit("telegram_test_result", {"success": bool(success), "error": "" if success else "Check config/telegram_config.py"})


# ── Video Processing Loop ─────────────────────
def video_processing_loop():
    global processing
    time.sleep(1)
    print("[SERVER] ▶ Starting video processing loop")
    processing = True

    while processing:
        frame = camera.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        total_start = time.time()
        detections, detect_ms = detector.detect(frame)

        recognize_ms = 0.0
        visitor_results = []
        now_ts = time.time()

        with visits_lock:
            # prune stale visits
            stale_keys = [k for k, v in active_visits.items() if now_ts - v.get("last_seen_ts", 0) > 8.0]
            for k in stale_keys:
                active_visits.pop(k, None)

            for det in detections:
                bbox = det["bbox"]
                face_crop, aligned_112, quality_ok, quality_reason = recognizer.preprocess_face(
                    frame, bbox, det.get("landmarks")
                )
                if face_crop is None or face_crop.size == 0:
                    continue

                name, confidence, embedding, rec_ms = recognizer.recognize(
                    face_crop,
                    database.known_visitors,
                    aligned_112=aligned_112,
                    quality_ok=quality_ok,
                    quality_reason=quality_reason,
                )
                recognize_ms += rec_ms

                is_stranger = name == "STRANGER"
                tracking_key = _match_tracking_key(bbox, now_ts)
                visit = _ensure_visit_state(tracking_key)
                visit["last_seen_ts"] = now_ts

                # Resolve known person id if matched
                known_person_id = None
                if not is_stranger:
                    matches = database.find_visitors_by_name(name)
                    if matches:
                        known_person_id = matches[0]["id"]
                    visit["known_person_id"] = known_person_id
                    visit["known_name"] = name
                    visit["status"] = "known"

                # DB event: one row per visit (tracking_key)
                event = None
                if database.is_connected:
                    event = database.find_open_event_for_tracking(tracking_key, max_age_seconds=120)
                    if event is None and visit.get("event_id"):
                        event = database.get_intrusion_event(visit["event_id"])

                    if event is None:
                        # Create event; store snapshot only for stranger/low-confidence
                        save_snapshot = is_stranger or (not quality_ok)
                        img_bytes = None
                        if save_snapshot:
                            ok, buf = cv2.imencode(".jpg", face_crop)
                            img_bytes = buf.tobytes() if ok else None
                        event = database.create_intrusion_event(
                            tracking_key=tracking_key,
                            known_person_id=known_person_id,
                            recognition_status="unknown" if is_stranger else "known",
                            confidence=float(confidence),
                            image_bytes=img_bytes,
                            status="open" if is_stranger else "known",
                        )
                    else:
                        # Update existing visit event
                        update_status = event.get("status", "open")
                        update_rec_status = event.get("recognition_status", "unknown")
                        if not is_stranger and known_person_id:
                            update_status = "known"
                            update_rec_status = "known"
                        elif event.get("status") == "ignored":
                            update_status = "ignored"
                            update_rec_status = "ignored"
                        database.touch_intrusion_event(
                            event["event_id"],
                            confidence=float(confidence),
                            known_person_id=known_person_id if known_person_id else event.get("known_person_id"),
                            recognition_status=update_rec_status,
                            status=update_status,
                        )
                        event = database.get_intrusion_event(event["event_id"]) or event

                    if event:
                        visit["event_id"] = event.get("event_id")
                        visit["status"] = event.get("status", visit.get("status"))
                        if event.get("known_person_id"):
                            visit["known_person_id"] = event.get("known_person_id")
                            is_stranger = False
                            if visit.get("known_name") is None:
                                p = database.get_person(event.get("known_person_id"))
                                if p:
                                    name = p.get("name", name)
                                    visit["known_name"] = name

                # Telegram alert for stranger visits (not known/ignored)
                if is_stranger and telegram.is_enabled and visit.get("status") not in ("known", "ignored"):
                    should_alert = (not visit.get("alert_sent")) and (now_ts - visit.get("last_alert_ts", 0) > 30)
                    if should_alert:
                        alert_result = telegram.send_stranger_alert(frame, bbox, event_id=visit.get("event_id"), tracking_key=tracking_key)
                        if alert_result:
                            visit["alert_sent"] = True
                            visit["last_alert_ts"] = now_ts
                            if isinstance(alert_result, dict) and database.is_connected and visit.get("event_id"):
                                try:
                                    tg_user = database.get_telegram_user()
                                    if not tg_user:
                                        tg_user = database.upsert_telegram_user(alert_result.get("chat_id"))
                                    telegram_id = tg_user.get("telegram_id") if tg_user else alert_result.get("chat_id")
                                    if telegram_id:
                                        database.create_telegram_alert(
                                            visit["event_id"], telegram_id, alert_result.get("message_id"), kind="stranger_alert"
                                        )
                                        database.update_intrusion_event(visit["event_id"], telegram_photo_sent_at=_now_iso())
                                except Exception as e:
                                    print(f"[DB] ⚠ could not record telegram alert: {e}")

                            telegram_bot.register_pending_alert(
                                visit.get("event_id"),
                                tracking_key=tracking_key,
                                embedding=embedding,
                                face_crop=face_crop,
                                bbox=bbox,
                                message_id=alert_result.get("message_id") if isinstance(alert_result, dict) else None,
                            )

                visitor_results.append(
                    {
                        "name": name,
                        "confidence": float(confidence),
                        "is_stranger": bool(is_stranger and visit.get("status") not in ("known", "ignored")),
                        "bbox": bbox,
                    }
                )

        total_ms = (time.time() - total_start) * 1000
        names = [v["name"] for v in visitor_results]
        annotated_frame = detector.draw_detections(frame.copy(), detections, names)
        cv2.putText(
            annotated_frame,
            f"DET: {detect_ms:.0f}ms  REC: {recognize_ms:.0f}ms  TOT: {total_ms:.0f}ms",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 65),
            1,
        )

        _, buffer = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_b64 = base64.b64encode(buffer).decode("utf-8")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        socketio.emit("video_frame", {"frame": frame_b64})
        socketio.emit(
            "detection_result",
            {
                "visitors": visitor_results,
                "latency": {
                    "detection": round(detect_ms, 1),
                    "recognition": round(recognize_ms, 1),
                    "total": round(total_ms, 1),
                },
                "timestamp": timestamp,
            },
        )

        elapsed = time.time() - total_start
        target_interval = 1.0 / 20
        if elapsed < target_interval:
            time.sleep(target_interval - elapsed)


# ── Application Entry Point ──────────────────
if __name__ == "__main__":
    print("\n" + "=" * 50)
    if camera.start():
        print("[SERVER] ✓ Camera started")
    else:
        print("[SERVER] ⚠ Camera failed - running without camera")

    print("=" * 50)
    print("  🌐 Open http://localhost:5000 in your browser")
    print("  Press Ctrl+C to stop")
    print("=" * 50 + "\n")

    video_thread = threading.Thread(target=video_processing_loop, daemon=True)
    video_thread.start()
    telegram_bot.start()

    try:
        socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\n[SERVER] Shutting down...")
    finally:
        processing = False
        telegram_bot.stop()
        camera.stop()
        print("[SERVER] ✓ Shutdown complete")