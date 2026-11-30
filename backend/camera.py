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

    def start(self):
        """Start camera capture in a background thread."""
        self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            # Fallback without DirectShow
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            print(f"[CAMERA] ✗ Failed to open camera source: {self.source}")
            return False

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAMERA] ✓ Opened camera ({actual_w}x{actual_h})")

        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self):
        """Continuously capture frames in background."""
        while self.running:
            ret, frame = self.cap.read()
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
        """Stop camera capture."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        print("[CAMERA] ✓ Camera stopped")

    @property
    def is_running(self):
        return self.running and self.cap is not None and self.cap.isOpened()
