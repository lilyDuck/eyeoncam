# ============================================
#  FACE DETECTOR MODULE
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Supports: OpenCV Haar (default), YOLOv8, SCRFD
# ============================================

import cv2
import numpy as np
import time
import os
import threading

# ── Model paths ───────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


class FaceDetector:
    """
    Face detection with multiple backend support.
    Falls back to OpenCV Haar Cascade if no ONNX models found.
    """

    def __init__(self, backend="auto"):
        """
        Initialize face detector.
        backend: "auto" | "opencv" | "yolov8" | "scrfd"
        """
        self.backend = backend
        self.detector = None
        self.confidence_threshold = 0.5
        # OpenCV cascades / ONNX sessions are not safe to call concurrently
        self._lock = threading.Lock()
        self._init_detector()

    def _init_detector(self):
        """Initialize the detection backend."""

        if self.backend == "auto":
            # Try SCRFD first, then YOLOv8, then OpenCV fallback
            if self._try_scrfd():
                self.backend = "scrfd"
                print("[DETECTOR] [OK] Using SCRFD backend")
            elif self._try_yolov8():
                self.backend = "yolov8"
                print("[DETECTOR] [OK] Using YOLOv8 backend")
            else:
                self._init_opencv()
                self.backend = "opencv"
                print("[DETECTOR] [OK] Using OpenCV Haar Cascade (fallback)")
        elif self.backend == "scrfd":
            if not self._try_scrfd():
                raise FileNotFoundError("SCRFD model not found in models/ directory")
        elif self.backend == "yolov8":
            if not self._try_yolov8():
                raise FileNotFoundError("YOLOv8 model not found in models/ directory")
        else:
            self._init_opencv()
            self.backend = "opencv"
            print("[DETECTOR] [OK] Using OpenCV Haar Cascade")

    # ── OpenCV Haar Cascade (always available) ──────────
    def _init_opencv(self):
        """Initialize OpenCV's built-in Haar Cascade face detector."""
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(cascade_path)

    # ── SCRFD via ONNX Runtime ──────────────────────────
    def _try_scrfd(self):
        """
        Try to load SCRFD ONNX model.
        Place your SCRFD model as: models/scrfd.onnx
        (e.g., scrfd_10g_bnkps.onnx renamed to scrfd.onnx)
        """
        model_path = os.path.join(MODELS_DIR, 'scrfd.onnx')
        if not os.path.exists(model_path):
            # Also check for common SCRFD filenames
            for name in ['scrfd_10g_bnkps.onnx', 'scrfd_2.5g_bnkps.onnx', 'scrfd_500m_bnkps.onnx']:
                alt_path = os.path.join(MODELS_DIR, name)
                if os.path.exists(alt_path):
                    model_path = alt_path
                    break
            else:
                return False

        try:
            import onnxruntime as ort
            self.detector = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            self._scrfd_input_name = self.detector.get_inputs()[0].name
            self._scrfd_input_shape = self.detector.get_inputs()[0].shape
            print(f"[DETECTOR] Loaded SCRFD from {model_path}")
            return True
        except Exception as e:
            print(f"[DETECTOR] Failed to load SCRFD: {e}")
            return False

    # ── YOLOv8 via Ultralytics ──────────────────────────
    def _try_yolov8(self):
        """
        Try to load YOLOv8 face detection model.
        Place your YOLOv8 model as: models/yolov8_face.pt
        (or yolov8n-face.pt, yolov8s-face.pt, etc.)
        """
        for name in ['YOLOv8_fd.pt', 'yolov8_fd.pt', 'yolov8_face.pt', 'yolov8n-face.pt', 'yolov8s-face.pt', 'yolov8n.pt', 'yolov8s.pt', 'yolov8_face.onnx']:
            model_path = os.path.join(MODELS_DIR, name)
            if os.path.exists(model_path):
                try:
                    from ultralytics import YOLO
                    self.detector = YOLO(model_path)
                    print(f"[DETECTOR] Loaded YOLOv8 from {model_path}")
                    return True
                except Exception as e:
                    print(f"[DETECTOR] Failed to load YOLOv8: {e}")
                    return False
        return False

    # ── Main detection method ───────────────────────────
    def detect(self, frame):
        """
        Detect faces in a frame.
        Returns: list of dicts with keys: bbox (x1,y1,x2,y2), confidence, landmarks
        """
        start_time = time.time()

        with self._lock:
            if self.backend == "opencv":
                results = self._detect_opencv(frame)
            elif self.backend == "scrfd":
                results = self._detect_scrfd(frame)
            elif self.backend == "yolov8":
                results = self._detect_yolov8(frame)
            else:
                results = []

        elapsed_ms = (time.time() - start_time) * 1000
        return results, elapsed_ms

    def _detect_opencv(self, frame):
        """Detect faces using OpenCV Haar Cascade."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        results = []
        for (x, y, w, h) in faces:
            results.append({
                "bbox": (int(x), int(y), int(x + w), int(y + h)),
                "confidence": 0.95,  # Haar doesn't give confidence
                "landmarks": None
            })
        return results

    def _detect_scrfd(self, frame):
        """
        Detect faces using SCRFD ONNX model.
        ─────────────────────────────────────────────
        HOW TO INTEGRATE YOUR SCRFD MODEL:

        1. Place your SCRFD .onnx file in the models/ folder
           Rename it to: scrfd.onnx
           (or use original name like scrfd_10g_bnkps.onnx)

        2. The model expects input shape [1, 3, 640, 640]
           - BGR image resized and normalized

        3. Outputs: scores, bboxes, keypoints (5-point landmarks)
        ─────────────────────────────────────────────
        """
        import onnxruntime as ort

        h, w = frame.shape[:2]
        target_size = 640

        # Resize while keeping aspect ratio
        scale = target_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h))

        # Pad to square
        padded = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        padded[:new_h, :new_w, :] = resized

        # Normalize: BGR → float32, transpose to NCHW
        blob = padded.astype(np.float32)
        blob = (blob - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)  # HWC → CHW
        blob = np.expand_dims(blob, axis=0)  # Add batch dim

        # Run inference
        outputs = self.detector.run(None, {self._scrfd_input_name: blob})

        results = []
        # Parse SCRFD outputs (varies by model variant)
        # Typically: stride-8 scores/bboxes, stride-16, stride-32
        # This is a simplified parser - adjust based on your specific model
        strides = [8, 16, 32]
        score_idx = 0
        bbox_idx = len(strides)
        kps_idx = 2 * len(strides)

        for i, stride in enumerate(strides):
            if score_idx + i >= len(outputs) or bbox_idx + i >= len(outputs):
                break

            scores = outputs[score_idx + i]
            bboxes = outputs[bbox_idx + i]
            has_kps = kps_idx + i < len(outputs)

            feat_h = target_size // stride
            feat_w = target_size // stride

            # Filter by confidence
            if len(scores.shape) == 3:
                scores = scores[0]
            if len(bboxes.shape) == 3:
                bboxes = bboxes[0]

            for idx in range(len(scores)):
                score = float(scores[idx][0]) if len(scores[idx].shape) > 0 else float(scores[idx])
                if score < self.confidence_threshold:
                    continue

                # Decode bbox
                row = idx // feat_w
                col = idx % feat_w
                cx = (col + 0.5) * stride
                cy = (row + 0.5) * stride

                if bboxes.shape[-1] >= 4:
                    dx, dy, dw, dh = bboxes[idx][:4]
                    x1 = (cx - dx * stride) / scale
                    y1 = (cy - dy * stride) / scale
                    x2 = (cx + dw * stride) / scale
                    y2 = (cy + dh * stride) / scale
                else:
                    continue

                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

                landmarks = None
                if has_kps:
                    kps_data = outputs[kps_idx + i]
                    if len(kps_data.shape) == 3:
                        kps_data = kps_data[0]
                    if idx < len(kps_data):
                        kps = kps_data[idx].reshape(-1, 2)
                        landmarks = [(int((col + 0.5 + kp[0]) * stride / scale),
                                      int((row + 0.5 + kp[1]) * stride / scale)) for kp in kps]

                results.append({
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": score,
                    "landmarks": landmarks
                })

        # NMS
        if results:
            results = self._nms(results, 0.4)

        return results

    def _detect_yolov8(self, frame):
        """
        Detect faces using YOLOv8.
        ─────────────────────────────────────────────
        HOW TO INTEGRATE YOUR YOLOv8 MODEL:

        1. Place your YOLOv8 .pt file in the models/ folder
           Rename to: yolov8_face.pt

        2. If using a custom-trained YOLOv8 for faces,
           it should output face bounding boxes.

        3. If using standard YOLOv8 (person detection),
           it will detect people (class 0 = person).
        ─────────────────────────────────────────────
        """
        yolo_results = self.detector(frame, conf=self.confidence_threshold, verbose=False)

        results = []
        for r in yolo_results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                results.append({
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "confidence": conf,
                    "landmarks": None
                })
        return results

    def _nms(self, detections, iou_threshold):
        """Non-Maximum Suppression."""
        if not detections:
            return []

        bboxes = np.array([d["bbox"] for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections])

        x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return [detections[i] for i in keep]

    def draw_detections(self, frame, detections, names=None):
        """
        Draw bounding boxes on frame with pixelated style.
        Green = known visitor, Red = stranger
        """
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            name = names[i] if names and i < len(names) else None

            if name and name != "STRANGER":
                color = (0, 255, 0)    # Green for known
                label = name
            else:
                color = (0, 0, 255)    # Red for stranger
                label = "STRANGER"

            # Draw thick pixelated border
            thickness = 3
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            # Corner accents (pixel style)
            corner_len = 15
            # Top-left
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness + 2)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness + 2)
            # Top-right
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness + 2)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness + 2)
            # Bottom-left
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness + 2)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness + 2)
            # Bottom-right
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness + 2)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness + 2)

            # Label background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), font, font_scale, (0, 0, 0), 2)

            # Confidence
            conf_text = f"{det['confidence']:.0%}"
            cv2.putText(frame, conf_text, (x1 + 5, y2 + 20), font, 0.5, color, 2)

        return frame
