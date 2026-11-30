# ============================================
#  REGISTER VISITOR - CLI Tool
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Usage: python register_visitor.py
#  Captures face from webcam and registers it
# ============================================

import cv2
import numpy as np
import sys
import os

from backend.face_detector import FaceDetector
from backend.face_recognizer import FaceRecognizer
from backend.database import Database


def main():
    print("=" * 50)
    print("  EYEONCAM - Visitor Registration Tool")
    print("=" * 50)

    # Initialize components
    print("\n[INIT] Loading face detector...")
    detector = FaceDetector(backend="auto")

    print("[INIT] Loading face recognizer...")
    recognizer = FaceRecognizer(backend="auto")

    print("[INIT] Connecting to database...")
    db = Database()
    db.connect()

    # Get visitor name
    name = input("\n>>> Enter visitor name: ").strip()
    if not name:
        print("[ERROR] Name cannot be empty!")
        return

    print(f"\n[INFO] Registering: {name}")
    print("[INFO] Press SPACE to capture, ESC to cancel\n")

    # Open camera
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera!")
        return

    captured = False
    face_crop = None
    embedding = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces
        detections, det_ms = detector.detect(frame)
        display = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, f"FACE ({det['confidence']:.0%})",
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Instructions overlay
        cv2.putText(display, "SPACE=Capture  ESC=Cancel",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"Faces: {len(detections)}  DET: {det_ms:.0f}ms",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 65), 1)

        cv2.imshow("EYEONCAM - Register Visitor", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("[CANCELLED] Registration cancelled")
            break
        elif key == 32:  # SPACE
            if detections:
                # Use largest face
                largest = max(detections,
                              key=lambda d: (d['bbox'][2]-d['bbox'][0]) * (d['bbox'][3]-d['bbox'][1]))
                x1, y1, x2, y2 = largest['bbox']
                h, w = frame.shape[:2]
                pad = 20
                x1, y1 = max(0, x1-pad), max(0, y1-pad)
                x2, y2 = min(w, x2+pad), min(h, y2+pad)
                face_crop = frame[y1:y2, x1:x2]

                # Get embedding
                embedding, emb_ms = recognizer.get_embedding(face_crop)
                if embedding is not None:
                    captured = True
                    print(f"[OK] Face captured! Embedding: {embedding.shape}, Time: {emb_ms:.1f}ms")
                    break
                else:
                    print("[ERROR] Could not extract face features. Try again.")
            else:
                print("[ERROR] No face detected! Move closer to the camera.")

    cap.release()
    cv2.destroyAllWindows()

    if not captured:
        return

    # Save to database
    _, img_buffer = cv2.imencode('.jpg', face_crop)
    img_bytes = img_buffer.tobytes()

    if db.is_connected:
        result = db.add_visitor(name, embedding, img_bytes)
        if result:
            print(f"\n[SUCCESS] ✓ {name} registered to Supabase!")
        else:
            print("\n[ERROR] Failed to save to database")
    else:
        # Save locally as fallback
        db.known_visitors.append({
            'id': len(db.known_visitors) + 1,
            'name': name,
            'embedding': embedding,
            'image_url': '',
        })
        print(f"\n[SUCCESS] ✓ {name} registered (offline mode)")
        print("[NOTE] Connect Supabase to persist across sessions")

    # Save face image locally too
    os.makedirs('registered_faces', exist_ok=True)
    save_path = f"registered_faces/{name.lower().replace(' ', '_')}.jpg"
    cv2.imwrite(save_path, face_crop)
    print(f"[SAVED] Face image: {save_path}")


if __name__ == '__main__':
    main()
