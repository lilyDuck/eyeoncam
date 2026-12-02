# ============================================
#  CAMERA MODULE - OpenCV Video Capture
#  EYEONCAM - Smart Surveillance System
# ============================================

import cv2
import threading
import time


class Camera:
    """Manages OpenCV webcam capture with thread-safe frame access."""

    def __init__(self, source=0, width=640, height=480, fps=30):
        """
        Initialize camera.
        source: 0 = default webcam, 1 = secondary camera, or RTSP URL
        """
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self._thread = None
        self._lifecycle_lock = threading.Lock()

    def start(self):
        """Start camera capture in a background thread."""
        with self._lifecycle_lock:
            if self.is_running:
                return True

            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                # Fallback without DirectShow
                cap.release()
                cap = cv2.VideoCapture(self.source)

            if not cap.isOpened():
                cap.release()
                self.cap = None
                print(f"[CAMERA] ✗ Failed to open camera source: {self.source}")
                return False

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[CAMERA] ✓ Opened camera ({actual_w}x{actual_h})")

            self.cap = cap
            with self.lock:
                self.frame = None
            self.running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            return True

    def _capture_loop(self):
        """Continuously capture frames in background."""
        cap = self.cap
        while self.running and cap is not None:
            try:
                ret, frame = cap.read()
            except Exception:
                break
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        """Get the latest frame (thread-safe)."""
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def stop(self):
        """Stop camera capture and release the device."""
        with self._lifecycle_lock:
            was_running = self.running
            self.running = False

            thread = self._thread
            if thread and thread is not threading.current_thread():
                thread.join(timeout=2)

            cap = self.cap
            self.cap = None
            self._thread = None
            if cap is not None:
                cap.release()

            with self.lock:
                self.frame = None

        if was_running:
            print("[CAMERA] ✓ Camera stopped")

    @property
    def is_running(self):
        return self.running and self.cap is not None and self.cap.isOpened()
