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
            "known_score": 0.0,
            "known_misses": 0,
            "auto_known": False,
            "manual_known": False,
            "history": [],
            "status": "open",
            "alert_sent": False,
            "last_alert_ts": 0.0,
        }
        active_visits[tracking_key] = visit
    return visit


# ── Temporal confirmation ─────────────────────
# A single frame is never enough to label someone.  We require the same
# known name to appear in at least CONFIRM_MIN_HITS of the last
# CONFIRM_WINDOW recognitions.  A confirmed identity is only cleared after
# CLEAR_MISSES unsupported frames, so a brief bad frame cannot flip the
# visit back and forth.
CONFIRM_WINDOW = 5
CONFIRM_MIN_HITS = 3
CLEAR_MISSES = 3
ALERT_GRACE_FRAMES = 5


def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _update_confirmed_identity(visit, raw_name, score, now_ts, threshold):
    """
    Update a visit's rolling recognition history and return the currently
    confirmed identity.

    Args:
        visit:     mutable visit state for one tracked person
        raw_name:  per-frame recognizer output ("STRANGER" or a name)
        score:     per-frame similarity score
        now_ts:    frame timestamp
        threshold: current similarity threshold

    Returns:
        (name or None, confidence)
    """
    history = visit.setdefault("history", [])
    history.append((raw_name, float(score), now_ts))
    if len(history) > CONFIRM_WINDOW:
        del history[:-CONFIRM_WINDOW]

    counts = {}
    scores = {}
    for name, sc, _ in history:
        if name == "STRANGER":
            continue
        counts[name] = counts.get(name, 0) + 1
        scores.setdefault(name, []).append(sc)

    candidate = None
    candidate_score = 0.0
    if counts:
        candidate = max(counts, key=lambda n: (counts[n], max(scores[n])))
        recent_names = [name for name, _, _ in history[-3:]]
        # The average score across the WHOLE window must also clear the
        # threshold.  This stops a face that alternates above/below the line
        # (e.g. 3 lucky frames + 2 clear strangers) from being confirmed.
        window_mean = sum(sc for _, sc, _ in history) / len(history)
        # Need enough total evidence AND recent support, so a label is not
        # kept alive by stale frames after the person has left.
        if (
            counts[candidate] < CONFIRM_MIN_HITS
            or recent_names.count(candidate) < 2
            or window_mean < threshold
        ):
            candidate = None
        else:
            candidate_score = _median(scores[candidate])

    previous = visit.get("known_name")
    if candidate:
        visit["known_name"] = candidate
        visit["known_score"] = candidate_score
        visit["known_misses"] = 0
        if candidate != previous:
            # Force the caller to resolve the new person's id.
            visit["known_person_id"] = None
            print(
                f"[VISIT] Confirmed known: {candidate} "
                f"({counts[candidate]}/{len(history)} frames, "
                f"median={candidate_score:.3f})"
            )
        return candidate, candidate_score

    # No usable candidate on this frame.  Keep the previous identity for a
    # short grace period, then clear it so a stranger cannot inherit it.
    if previous:
        misses = visit.get("known_misses", 0) + 1
        visit["known_misses"] = misses
        if misses < CLEAR_MISSES:
            return previous, float(visit.get("known_score", 0.0))
        print(f"[VISIT] Cleared known identity: {previous} ({CLEAR_MISSES} unsupported frames)")
        visit["known_name"] = None
        visit["known_person_id"] = None
        visit["known_score"] = 0.0
        visit["known_misses"] = 0

    return None, 0.0


# ── Routes ────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/visitors", methods=["GET"])
def get_visitors():
    return jsonify(database.get_all_visitors())


def _system_status_payload():
    return {
        "camera": camera.is_running,
        "detector": detector.backend,
        "recognizer": recognizer.backend,
        "database": database.is_connected,
        "telegram": telegram.is_enabled,
    }


@app.route("/api/status", methods=["GET"])
def get_status():
    return jsonify(_system_status_payload())


@app.route("/api/camera/start", methods=["POST"])
def start_camera():
    if camera.is_running:
        return jsonify({"success": True, "camera": True, "message": "Camera already running"})
    ok = camera.start()
    socketio.emit("system_status", _system_status_payload())
    if not ok:
        return (
            jsonify(
                {
                    "success": False,
                    "camera": bool(camera.is_running),
                    "error": "Could not open the camera. Check that it is not in use.",
                }
            ),
            500,
        )
    return jsonify({"success": True, "camera": True})


@app.route("/api/camera/stop", methods=["POST"])
def stop_camera():
    camera.stop()
    socketio.emit("system_status", _system_status_payload())
    return jsonify({"success": True, "camera": bool(camera.is_running)})


# ── Socket.IO Events ─────────────────────────
@socketio.on("connect")
def handle_connect():
    print(f"[SERVER] Client connected: {request.sid}")
    emit("system_status", _system_status_payload())


@socketio.on("disconnect")
def handle_disconnect():
    print(f"[SERVER] Client disconnected: {request.sid}")


@socketio.on("get_status")
def handle_get_status():
    emit("system_status", _system_status_payload())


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

                raw_name, confidence, embedding, rec_ms = recognizer.recognize(
                    face_crop,
                    database.known_visitors,
                    aligned_112=aligned_112,
                    quality_ok=quality_ok,
                    quality_reason=quality_reason,
                )
                recognize_ms += rec_ms

                tracking_key = _match_tracking_key(bbox, now_ts)
                visit = _ensure_visit_state(tracking_key)
                visit["last_seen_ts"] = now_ts

                # Manual confirmations (Telegram "Known person") are final for
                # this event; don't run automatic temporal voting against them.
                if visit.get("manual_known") and visit.get("known_name"):
                    confirmed_name = visit["known_name"]
                    confirmed_score = float(visit.get("known_score", 0.0))
                    known_person_id = visit.get("known_person_id")
                    is_known = True
                else:
                    # Temporal confirmation: never label a visit from one frame.
                    previous_known = visit.get("known_name")
                    confirmed_name, confirmed_score = _update_confirmed_identity(
                        visit, raw_name, confidence, now_ts,
                        recognizer.similarity_threshold,
                    )

                    known_person_id = None
                    if confirmed_name:
                        if (
                            confirmed_name != previous_known
                            or visit.get("known_person_id") is None
                        ):
                            matches = database.find_visitors_by_name(confirmed_name)
                            if matches:
                                visit["known_person_id"] = matches[0]["id"]
                            else:
                                print(f"[VISIT] Identity no longer exists: {confirmed_name}")
                                visit["known_name"] = None
                                visit["known_person_id"] = None
                                confirmed_name = None
                        known_person_id = visit.get("known_person_id")

                    is_known = confirmed_name is not None

                # DB event: one row per visit (tracking_key)
                event = None
                if database.is_connected:
                    event = database.find_open_event_for_tracking(tracking_key, max_age_seconds=120)
                    if event is None and visit.get("event_id"):
                        event = database.get_intrusion_event(visit["event_id"])

                    if event is None:
                        # Always start as unknown/open.  Only temporal
                        # confirmation can upgrade the event to "known", so a
                        # single false-positive frame cannot label the visit.
                        save_snapshot = (not is_known) or (not quality_ok)
                        img_bytes = None
                        if save_snapshot:
                            ok, buf = cv2.imencode(".jpg", face_crop)
                            img_bytes = buf.tobytes() if ok else None
                        event = database.create_intrusion_event(
                            tracking_key=tracking_key,
                            known_person_id=None,
                            recognition_status="unknown",
                            confidence=float(confidence),
                            image_bytes=img_bytes,
                            status="open",
                        )
                    else:
                        if event.get("status") == "ignored":
                            # Respect a human "Ignore" decision.
                            database.touch_intrusion_event(
                                event["event_id"], confidence=float(confidence)
                            )
                        elif is_known:
                            database.touch_intrusion_event(
                                event["event_id"],
                                confidence=float(confirmed_score),
                                known_person_id=known_person_id,
                                recognition_status="known",
                                status="known",
                            )
                            if not visit.get("manual_known"):
                                visit["auto_known"] = True
                        elif event.get("status") == "known" and not visit.get("auto_known"):
                            # A human confirmed this event earlier; keep it known.
                            database.touch_intrusion_event(
                                event["event_id"], confidence=float(confidence)
                            )
                        elif event.get("status") == "known":
                            # Temporal confirmation cleared an automatic match:
                            # reopen the event instead of keeping a stale label.
                            database.touch_intrusion_event(
                                event["event_id"],
                                confidence=float(confidence),
                                known_person_id=None,
                                recognition_status="unknown",
                                status="open",
                            )
                            visit["auto_known"] = False
                        else:
                            database.touch_intrusion_event(
                                event["event_id"], confidence=float(confidence)
                            )
                        event = database.get_intrusion_event(event["event_id"]) or event

                    if event:
                        visit["event_id"] = event.get("event_id")
                        visit["status"] = event.get("status", visit.get("status"))
                        if (
                            event.get("status") == "known"
                            and not visit.get("auto_known")
                            and event.get("known_person_id")
                            and not confirmed_name
                        ):
                            # Manual confirmation: show the human-selected name.
                            person = database.get_person(event.get("known_person_id"))
                            if person:
                                confirmed_name = person.get("name") or "KNOWN"
                                confirmed_score = float(confidence)
                                visit["known_name"] = confirmed_name
                                visit["known_person_id"] = event.get("known_person_id")
                                visit["manual_known"] = True

                        if visit.get("manual_known") and event.get("status") != "known":
                            # A human later reopened/ignored this event.
                            visit["manual_known"] = False
                            visit["known_name"] = None
                            visit["known_person_id"] = None
                            visit["history"] = []
                            confirmed_name = None
                            confirmed_score = 0.0

                        if event.get("known_person_id") and not visit.get("known_person_id"):
                            visit["known_person_id"] = event.get("known_person_id")

                is_known = confirmed_name is not None

                # Telegram alert for stranger visits (not known/ignored).
                # Wait a few frames so temporal confirmation can settle first.
                if (
                    not is_known
                    and telegram.is_enabled
                    and visit.get("status") not in ("known", "ignored")
                ):
                    enough_frames = len(visit.get("history", [])) >= ALERT_GRACE_FRAMES
                    should_alert = (
                        enough_frames
                        and not visit.get("alert_sent")
                        and (now_ts - visit.get("last_alert_ts", 0) > 30)
                    )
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

                display_name = confirmed_name or "STRANGER"
                display_confidence = float(confirmed_score if confirmed_name else confidence)
                visitor_results.append(
                    {
                        "name": display_name,
                        "confidence": display_confidence,
                        "is_stranger": bool(
                            not is_known and visit.get("status") not in ("known", "ignored")
                        ),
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