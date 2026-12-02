# ============================================
#  FACE RECOGNIZER MODULE (v2 — hardened)
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Changes from v1:
#    ✓ Strict cosine-similarity threshold (0.60)
#    ✓ Margin check: best match must beat second-best by ≥0.08
#    ✓ Multi-embedding support: averages across all stored embeddings
#    ✓ Face quality gate: rejects tiny, blurry, or extreme-angle faces
#    ✓ Landmark-based alignment (when landmarks are available)
#    ✓ Consistent preprocessing for enrollment AND recognition
#    ✓ Debug logging of every comparison score
# ============================================

import cv2
import numpy as np
import time
import os
import json
import logging

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

# ── Logging setup ─────────────────────────────
logger = logging.getLogger("eyeoncam.recognizer")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[RECOGNIZER] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.DEBUG)

# ── Standard alignment destination landmarks ──
# 5-point reference for a 112×112 ArcFace crop (left-eye, right-eye,
# nose-tip, left-mouth, right-mouth).  These are the coordinates the
# model was trained on — aligning to them removes in-plane rotation,
# scale, and translation so the network sees the face the same way
# every time.
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class FaceRecognizer:
    """
    Face recognition with ArcFace or OpenCV LBPH fallback.
    Compares detected faces against known visitor embeddings.
    """

    # ── Quality-gate thresholds ───────────────────────
    MIN_FACE_SIZE   = 80      # px – faces smaller than this are too low-res
    MIN_SHARPNESS   = 40.0    # Laplacian variance – below this = too blurry
    MAX_YAW_RATIO   = 0.38    # eye-centre offset / face-width  (> ~25° yaw)

    def __init__(self, backend="auto"):
        """
        Initialize face recognizer.
        backend: "auto" | "arcface" | "opencv"
        """
        self.backend = backend
        self.recognizer = None

        # ── Thresholds ────────────────────────────────
        # Cosine similarity must EXCEED this to be considered a match.
        # 0.60 is a security-first operating point for this model: the
        # 0.45 checkpoint threshold is the equal-error point, which is far
        # too permissive for continuous surveillance.
        self.similarity_threshold = 0.60

        # The best match must beat the runner-up by at least this much,
        # otherwise the result is ambiguous and we return STRANGER.
        self.margin_threshold = 0.08

        self.lbph_threshold = 70  # LBPH confidence (lower = better)
        self._init_recognizer()

    # ── Backend initialisation ────────────────────────

    def _init_recognizer(self):
        """Initialize the recognition backend."""
        if self.backend == "auto":
            if self._try_arcface():
                self.backend = "arcface"
                logger.info("✓ Using ArcFace backend")
            else:
                self._init_opencv_lbph()
                self.backend = "opencv"
                logger.info("✓ Using OpenCV LBPH (fallback)")
        elif self.backend == "arcface":
            if not self._try_arcface():
                raise FileNotFoundError("ArcFace model not found in models/ directory")
        else:
            self._init_opencv_lbph()
            self.backend = "opencv"
            logger.info("✓ Using OpenCV LBPH")

    def _init_opencv_lbph(self):
        """Initialize OpenCV LBPH face recognizer."""
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=2, neighbors=16, grid_x=8, grid_y=8
        )
        self._lbph_trained = False
        self._lbph_labels = {}

    def _try_arcface(self):
        """
        Try to load ArcFace ONNX model for face embedding.
        """
        search_names = [
            'arcface.onnx',
            'w600k_r50.onnx',
            'glintr100.onnx',
            'arcface_r100.onnx',
            'arcface_r50.onnx',
        ]

        model_path = None
        for name in search_names:
            path = os.path.join(MODELS_DIR, name)
            if os.path.exists(path):
                model_path = path
                break

        if not model_path:
            buffalo_path = os.path.join(MODELS_DIR, 'buffalo_l', 'w600k_r50.onnx')
            if os.path.exists(buffalo_path):
                model_path = buffalo_path

        if not model_path:
            return False

        try:
            import onnxruntime as ort
            self.recognizer = ort.InferenceSession(
                model_path,
                providers=['CPUExecutionProvider']
            )
            self._arcface_input_name = self.recognizer.get_inputs()[0].name
            self._arcface_input_shape = self.recognizer.get_inputs()[0].shape
            logger.info(f"Loaded ArcFace from {model_path}")
            logger.info(f"Input shape: {self._arcface_input_shape}")

            # Load calibrated threshold from metadata (if present)
            meta_path = os.path.join(MODELS_DIR, 'arcface_metadata.json')
            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                if meta.get('threshold'):
                    loaded = float(meta['threshold'])
                    # Safety: never weaken past 0.60 from metadata.  If the
                    # metadata still carries an old benchmark threshold
                    # (e.g. 0.45), the runtime keeps the safer floor.
                    self.similarity_threshold = max(loaded, 0.60)
                    logger.info(f"Threshold from metadata: {self.similarity_threshold:.4f}")
            except Exception:
                pass

            return True
        except Exception as e:
            logger.error(f"Failed to load ArcFace: {e}")
            return False

    # ══════════════════════════════════════════════════
    #  QUALITY GATE
    # ══════════════════════════════════════════════════
    # WHY: Low-quality faces produce noisy embeddings that land in the
    # wrong part of the feature space, causing false matches.  Rejecting
    # them early is cheaper and more reliable than trying to match them.

    def check_face_quality(self, face_img, landmarks=None):
        """
        Reject faces that are too small, too blurry, or at an extreme angle.

        Returns:
            (passes: bool, reason: str)
        """
        h, w = face_img.shape[:2]

        # ── Size check ────────────────────────────────
        # Faces under ~80 px contain too few pixels for a reliable
        # 112×112 upscale — the network hallucinates detail.
        if w < self.MIN_FACE_SIZE or h < self.MIN_FACE_SIZE:
            return False, f"face_too_small ({w}x{h} < {self.MIN_FACE_SIZE}px)"

        # ── Blur check ────────────────────────────────
        # Laplacian highlights edges; its variance is low when the image
        # is blurry.  Motion blur and out-of-focus both kill it.
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharpness < self.MIN_SHARPNESS:
            return False, f"too_blurry (sharpness={sharpness:.1f} < {self.MIN_SHARPNESS})"

        # ── Yaw check (requires landmarks) ────────────
        # If we know the two eye positions, the horizontal offset of
        # their midpoint relative to the face centre tells us roughly
        # how far the head is turned.  Past ~25° the half-face that's
        # foreshortened hurts ArcFace accuracy a lot.
        if landmarks is not None and len(landmarks) >= 2:
            left_eye  = np.array(landmarks[0], dtype=np.float32)
            right_eye = np.array(landmarks[1], dtype=np.float32)
            eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
            face_mid_x = w / 2.0
            yaw_ratio = abs(eye_mid_x - face_mid_x) / max(w, 1)
            if yaw_ratio > self.MAX_YAW_RATIO:
                return False, f"extreme_yaw (ratio={yaw_ratio:.2f} > {self.MAX_YAW_RATIO})"

        return True, "ok"

    # ══════════════════════════════════════════════════
    #  FACE ALIGNMENT
    # ══════════════════════════════════════════════════
    # WHY: ArcFace is trained on faces that are affine-warped to a
    # canonical position using 5-point landmarks.  If we skip this step
    # and just resize the bbox crop, any head tilt or off-centre
    # detection shifts the features the network sees, producing an
    # embedding that doesn't match the enrolled one — even for the same
    # person.

    @staticmethod
    def align_face(face_img, landmarks, target_size=112):
        """
        Align a face using an affine transform from detected 5-point
        landmarks to the ArcFace reference template.

        Args:
            face_img: BGR crop containing the face
            landmarks: list of (x, y) tuples — at least the first 5
                       [left_eye, right_eye, nose, left_mouth, right_mouth]
                       in *crop-local* coordinates.
            target_size: output square size (default 112 for ArcFace)

        Returns:
            aligned 112×112 BGR image, or None on failure
        """
        if landmarks is None or len(landmarks) < 5:
            return None

        src_pts = np.array(landmarks[:5], dtype=np.float32)
        dst_pts = ARCFACE_DST.copy()

        # Estimate a similarity transform (rotation + uniform scale + translation)
        tform = cv2.estimateAffinePartial2D(src_pts, dst_pts)[0]
        if tform is None:
            return None

        aligned = cv2.warpAffine(
            face_img, tform, (target_size, target_size),
            borderValue=(0, 0, 0)
        )
        return aligned

    # ══════════════════════════════════════════════════
    #  UNIFIED PREPROCESSING  (enrollment + recognition)
    # ══════════════════════════════════════════════════
    # WHY: v1 used different padding in enrollment (pad=20) vs.
    # recognition (no padding).  The two paths produced embeddings in
    # slightly different subspaces of the feature space, hurting match
    # scores for genuinely identical people.  This single method is now
    # called by BOTH paths.

    def preprocess_face(self, frame, bbox, landmarks=None):
        """
        Crop, optionally align, and prepare a face for embedding.

        This is the ONE function both enrollment and live recognition
        must use, so the face the model sees is always identical for the
        same physical input.

        Args:
            frame: full BGR frame
            bbox: (x1, y1, x2, y2) tight face box from detector
            landmarks: optional 5-point landmarks in *frame* coordinates

        Returns:
            (face_crop_for_display, aligned_112, quality_ok, quality_reason)
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        # ── Uniform padding (10% of face size) ────────
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * 0.1)
        pad_y = int(bh * 0.1)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        face_crop = frame[cy1:cy2, cx1:cx2]

        if face_crop.size == 0:
            return None, None, False, "empty_crop"

        # ── Quality gate ──────────────────────────────
        # Convert landmarks from frame coords to crop coords for the
        # quality check
        crop_landmarks = None
        if landmarks is not None and len(landmarks) >= 2:
            crop_landmarks = [(lx - cx1, ly - cy1) for (lx, ly) in landmarks]

        quality_ok, quality_reason = self.check_face_quality(face_crop, crop_landmarks)

        # ── Alignment ─────────────────────────────────
        aligned = None
        if landmarks is not None and len(landmarks) >= 5:
            # Align directly from the full frame (more accurate than
            # from the padded crop)
            frame_landmarks = [(lx, ly) for (lx, ly) in landmarks]
            aligned = self.align_face(frame, frame_landmarks, target_size=112)

        if aligned is None:
            # Fallback: simple resize (no landmarks available)
            if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                return face_crop, None, False, "crop_too_small_for_resize"
            aligned = cv2.resize(face_crop, (112, 112))

        return face_crop, aligned, quality_ok, quality_reason

    # ══════════════════════════════════════════════════
    #  EMBEDDING EXTRACTION
    # ══════════════════════════════════════════════════

    def get_embedding(self, face_img, aligned_112=None):
        """
        Extract face embedding.

        Args:
            face_img: BGR face crop (used as fallback if aligned_112 is None)
            aligned_112: pre-aligned 112×112 image (preferred)

        Returns:
            (embedding_vector, elapsed_ms)
        """
        start_time = time.time()

        if self.backend == "arcface":
            embedding = self._get_arcface_embedding(face_img, aligned_112)
        else:
            embedding = self._get_lbph_features(face_img)

        elapsed_ms = (time.time() - start_time) * 1000
        return embedding, elapsed_ms

    def _get_arcface_embedding(self, face_img, aligned_112=None):
        """
        Get 512-dim face embedding using ArcFace.
        Uses the pre-aligned image when available, otherwise falls back
        to a simple resize.
        """
        if aligned_112 is not None:
            img = aligned_112
        else:
            if face_img.shape[0] < 10 or face_img.shape[1] < 10:
                return None
            img = cv2.resize(face_img, (112, 112))

        # Convert BGR → RGB and normalize to [-1, 1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32)
        img = (img - 127.5) / 127.5

        # Transpose to NCHW format
        img = img.transpose(2, 0, 1)   # HWC → CHW
        img = np.expand_dims(img, 0)    # Add batch dim

        outputs = self.recognizer.run(None, {self._arcface_input_name: img})
        embedding = outputs[0][0]

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm < 1e-10:
            return None
        embedding = embedding / norm
        return embedding

    def _get_lbph_features(self, face_img):
        """Get simple feature vector using grayscale histogram (fallback)."""
        if face_img.shape[0] < 10 or face_img.shape[1] < 10:
            return None
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY) if len(face_img.shape) == 3 else face_img
        resized = cv2.resize(gray, (100, 100))
        hist = cv2.calcHist([resized], [0], None, [256], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist

    # ══════════════════════════════════════════════════
    #  RECOGNITION / MATCHING  (the core logic, hardened)
    # ══════════════════════════════════════════════════

    def recognize(self, face_img, known_visitors, aligned_112=None,
                  quality_ok=True, quality_reason="ok"):
        """
        Recognize a face against known visitors.

        Args:
            face_img:        BGR face crop from detection
            known_visitors:  list of dicts with 'name' and 'embedding'
                             (embedding may be a single vector OR a list of vectors)
            aligned_112:     pre-aligned 112×112 image (from preprocess_face)
            quality_ok:      result of check_face_quality
            quality_reason:  human-readable reason if quality_ok is False

        Returns:
            (name, confidence, embedding, elapsed_ms)
            name = "STRANGER" if no match found or quality is too low
        """
        start_time = time.time()

        # ── Reject low-quality faces immediately ──────
        if not quality_ok:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.debug(f"REJECTED — quality gate: {quality_reason}")
            return "STRANGER", 0.0, None, elapsed_ms

        # ── Extract embedding ─────────────────────────
        embedding, _ = self.get_embedding(face_img, aligned_112)
        if embedding is None:
            elapsed_ms = (time.time() - start_time) * 1000
            logger.debug("REJECTED — embedding extraction failed")
            return "STRANGER", 0.0, None, elapsed_ms

        if not known_visitors:
            elapsed_ms = (time.time() - start_time) * 1000
            return "STRANGER", 0.0, embedding, elapsed_ms

        # ── Compare against every enrolled identity ───
        # Each visitor may have ONE embedding (legacy) or MULTIPLE
        # embeddings (new multi-enroll).  For multi-embedding we take
        # the MAXIMUM similarity across all stored vectors for that
        # person — this lets us handle different poses/lighting.
        scores = []  # (score, name)

        for visitor in known_visitors:
            if visitor.get("embedding") is None:
                continue

            visitor_emb = visitor["embedding"]

            if self.backend == "arcface":
                score = self._best_cosine_score(embedding, visitor_emb)
            else:
                score = self._histogram_score(embedding, visitor_emb)

            scores.append((score, visitor["name"]))

        if not scores:
            elapsed_ms = (time.time() - start_time) * 1000
            return "STRANGER", 0.0, embedding, elapsed_ms

        # ── Sort descending by score ──────────────────
        scores.sort(key=lambda x: x[0], reverse=True)

        best_score, best_name = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else 0.0

        # ── Debug: log every comparison ───────────────
        logger.debug("─── Recognition scores ───")
        for rank, (sc, nm) in enumerate(scores[:5], 1):
            tag = " ◄ BEST" if rank == 1 else ""
            logger.debug(f"  #{rank}  {nm:20s}  sim={sc:.4f}{tag}")
        logger.debug(f"  threshold={self.similarity_threshold:.4f}  "
                     f"margin_required={self.margin_threshold:.4f}")

        # ── Decision logic ────────────────────────────
        decision = "STRANGER"
        final_score = best_score

        if self.backend == "arcface":
            if best_score < self.similarity_threshold:
                # RULE 1: Score below threshold → Unknown
                decision = "STRANGER"
                logger.debug(f"  DECISION: STRANGER (score {best_score:.4f} "
                             f"< threshold {self.similarity_threshold:.4f})")

            elif (best_score - second_score) < self.margin_threshold and len(scores) > 1:
                # RULE 2: Ambiguous — best and runner-up are too close
                decision = "STRANGER"
                margin = best_score - second_score
                logger.debug(f"  DECISION: STRANGER — ambiguous "
                             f"(margin={margin:.4f} < {self.margin_threshold:.4f}, "
                             f"best={best_name} vs {scores[1][1]})")

            else:
                # RULE 3: Clear match
                decision = best_name
                logger.debug(f"  DECISION: {best_name} ✓ (score={best_score:.4f})")
        else:
            # LBPH / histogram fallback (kept for compatibility)
            if best_score > 0.7:
                decision = best_name

        elapsed_ms = (time.time() - start_time) * 1000
        return decision, final_score, embedding, elapsed_ms

    # ── Multi-embedding comparison helpers ────────────

    @staticmethod
    def _cosine_sim(a, b):
        """Cosine similarity between two L2-normalised vectors."""
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def _best_cosine_score(self, query_emb, stored):
        """
        Compare query against one or many stored embeddings.
        Returns the BEST (maximum) cosine similarity.

        WHY max instead of average?  An enrolled person photographed
        from the front and from the side will have two quite different
        embeddings.  The live face will be close to ONE of them — taking
        the max finds that one.  Averaging would dilute it.
        """
        stored = np.array(stored, dtype=np.float32)
        if stored.ndim == 1:
            # Single embedding (legacy format)
            return self._cosine_sim(query_emb, stored)
        else:
            # Multiple embeddings — take the best match
            best = -1.0
            for emb in stored:
                s = self._cosine_sim(query_emb, emb)
                if s > best:
                    best = s
            return best

    def _histogram_score(self, query_emb, stored):
        """Histogram comparison for LBPH fallback."""
        stored = np.array(stored, dtype=np.float32)
        if stored.ndim == 1:
            return float(cv2.compareHist(
                query_emb.reshape(-1, 1).astype(np.float32),
                stored.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL
            ))
        else:
            best = -1.0
            for emb in stored:
                s = float(cv2.compareHist(
                    query_emb.reshape(-1, 1).astype(np.float32),
                    emb.reshape(-1, 1).astype(np.float32),
                    cv2.HISTCMP_CORREL
                ))
                if s > best:
                    best = s
            return best

    # ── Training helper (LBPH only) ───────────────────

    def train_lbph(self, faces, labels):
        """Train LBPH recognizer with face images and label IDs (offline mode)."""
        if self.backend != "opencv":
            return
        gray_faces = []
        for face in faces:
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if len(face.shape) == 3 else face
            gray_faces.append(cv2.resize(gray, (100, 100)))
        self.recognizer.train(gray_faces, np.array(labels))
        self._lbph_trained = True
