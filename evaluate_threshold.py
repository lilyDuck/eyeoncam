# ============================================
#  THRESHOLD EVALUATION SCRIPT
#  EYEONCAM - Smart Surveillance System
# ============================================
#
#  Computes False Accept Rate (FAR) and False Reject Rate (FRR)
#  at different thresholds so you can pick the best operating point.
#
#  USAGE
#  ─────
#  1) Create a folder structure like:
#
#       eval_data/
#         person_A/
#           img1.jpg          ← clear, front-facing photos
#           img2.jpg
#         person_B/
#           img1.jpg
#           img2.jpg
#         ...
#
#  2) Run:
#       python evaluate_threshold.py --data eval_data
#
#  The script pairs every image with every other image, labels each
#  pair as "genuine" (same person) or "impostor" (different people),
#  computes the cosine similarity, and prints FAR / FRR at every
#  threshold from 0.20 to 0.70.
#
#  The Equal Error Rate (EER) — where FAR ≈ FRR — is highlighted.
#  Choose a threshold slightly ABOVE the EER for a security-critical
#  system (low FAR, possibly higher FRR).
# ============================================

import os
import sys
import argparse
import itertools
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.face_detector import FaceDetector
from backend.face_recognizer import FaceRecognizer


def load_eval_dataset(data_dir):
    """
    Load evaluation images from a folder tree.
    Returns: list of (person_name, image_path) tuples
    """
    samples = []
    for person_name in sorted(os.listdir(data_dir)):
        person_dir = os.path.join(data_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
        for fname in sorted(os.listdir(person_dir)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                samples.append((person_name, os.path.join(person_dir, fname)))
    return samples


def extract_embedding(img_path, detector, recognizer):
    """
    Detect the largest face, preprocess, and extract its embedding.
    Returns the embedding vector or None.
    """
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"  ⚠ Could not read: {img_path}")
        return None

    detections, _ = detector.detect(frame)
    if not detections:
        print(f"  ⚠ No face detected: {img_path}")
        return None

    largest = max(detections, key=lambda d: (d['bbox'][2] - d['bbox'][0]) * (d['bbox'][3] - d['bbox'][1]))

    face_crop, aligned_112, quality_ok, quality_reason = recognizer.preprocess_face(
        frame, largest['bbox'], largest.get('landmarks')
    )

    if face_crop is None:
        print(f"  ⚠ Could not crop: {img_path}")
        return None

    if not quality_ok:
        print(f"  ⚠ Low quality ({quality_reason}): {img_path}")
        # Still extract — we want to see how quality affects scores
        pass

    embedding, _ = recognizer.get_embedding(face_crop, aligned_112)
    return embedding


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def evaluate(data_dir, thresholds=None):
    """Main evaluation loop."""
    if thresholds is None:
        thresholds = np.arange(0.20, 0.71, 0.01)

    print("=" * 60)
    print("  EYEONCAM — Threshold Evaluation")
    print("=" * 60)

    # Init models
    detector = FaceDetector(backend="auto")
    recognizer = FaceRecognizer(backend="auto")

    # Load data
    samples = load_eval_dataset(data_dir)
    if len(samples) < 2:
        print(f"✗ Need at least 2 images. Found {len(samples)} in '{data_dir}'")
        print("  Create subfolders per person with face images.")
        sys.exit(1)

    persons = set(name for name, _ in samples)
    print(f"\n  Persons:  {len(persons)}")
    print(f"  Images:   {len(samples)}")
    for p in sorted(persons):
        count = sum(1 for n, _ in samples if n == p)
        print(f"    • {p}: {count} images")

    # Extract embeddings
    print(f"\n  Extracting embeddings...")
    embeddings = {}  # img_path → embedding
    for name, path in samples:
        emb = extract_embedding(path, detector, recognizer)
        if emb is not None:
            embeddings[path] = (name, emb)
        else:
            print(f"  ✗ Skipped: {path}")

    if len(embeddings) < 2:
        print("✗ Not enough valid embeddings to evaluate.")
        sys.exit(1)

    # Generate all pairs
    paths = list(embeddings.keys())
    genuine_scores = []
    impostor_scores = []

    for p1, p2 in itertools.combinations(paths, 2):
        name1, emb1 = embeddings[p1]
        name2, emb2 = embeddings[p2]
        sim = cosine_similarity(emb1, emb2)

        if name1 == name2:
            genuine_scores.append(sim)
        else:
            impostor_scores.append(sim)

    print(f"\n  Genuine pairs:   {len(genuine_scores)}")
    print(f"  Impostor pairs:  {len(impostor_scores)}")

    if not genuine_scores:
        print("\n⚠ No genuine pairs — need ≥2 images for at least one person.")
        print("  Can still show impostor distribution.\n")

    if not impostor_scores:
        print("\n⚠ No impostor pairs — need images from ≥2 different people.")
        print("  Can still show genuine distribution.\n")

    # Print score distributions
    if genuine_scores:
        print(f"\n  Genuine score range:  "
              f"min={min(genuine_scores):.4f}  "
              f"mean={np.mean(genuine_scores):.4f}  "
              f"max={max(genuine_scores):.4f}")
    if impostor_scores:
        print(f"  Impostor score range: "
              f"min={min(impostor_scores):.4f}  "
              f"mean={np.mean(impostor_scores):.4f}  "
              f"max={max(impostor_scores):.4f}")

    # Evaluate at each threshold
    print(f"\n{'─' * 60}")
    print(f"  {'Threshold':>10}  {'FAR':>8}  {'FRR':>8}  {'Notes'}")
    print(f"{'─' * 60}")

    best_eer_diff = float('inf')
    best_eer_threshold = 0.0

    for t in thresholds:
        # FAR = fraction of impostor pairs INCORRECTLY accepted (score >= threshold)
        if impostor_scores:
            far = sum(1 for s in impostor_scores if s >= t) / len(impostor_scores)
        else:
            far = 0.0

        # FRR = fraction of genuine pairs INCORRECTLY rejected (score < threshold)
        if genuine_scores:
            frr = sum(1 for s in genuine_scores if s < t) / len(genuine_scores)
        else:
            frr = 0.0

        # Track EER
        eer_diff = abs(far - frr)
        notes = ""
        if eer_diff < best_eer_diff:
            best_eer_diff = eer_diff
            best_eer_threshold = t

        # Highlight interesting points
        if abs(t - 0.45) < 0.005:
            notes = "  ◄ CURRENT THRESHOLD"
        if abs(t - best_eer_threshold) < 0.005 and t >= 0.30:
            notes += "  ◄ ≈ EER"

        print(f"  {t:>10.2f}  {far:>7.1%}  {frr:>7.1%}{notes}")

    print(f"{'─' * 60}")
    print(f"\n  ≈ Equal Error Rate at threshold ≈ {best_eer_threshold:.2f}")
    print(f"    (FAR ≈ FRR ≈ {best_eer_diff:.1%} at that point)")
    print()
    print("  RECOMMENDATION:")
    print("  ─────────────────────────────────────────────")
    print(f"  • Security-first (low FAR):  use threshold = {min(best_eer_threshold + 0.05, 0.60):.2f}")
    print(f"  • Balanced (EER):            use threshold = {best_eer_threshold:.2f}")
    print(f"  • Convenience (low FRR):     use threshold = {max(best_eer_threshold - 0.05, 0.25):.2f}")
    print()
    print("  To change: edit 'similarity_threshold' in backend/face_recognizer.py")
    print("  or set 'threshold' in models/arcface_metadata.json")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate face recognition thresholds")
    parser.add_argument("--data", type=str, default="eval_data",
                        help="Path to evaluation data directory (default: eval_data)")
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        print(f"✗ Data directory not found: {args.data}")
        print()
        print("Create a folder structure like:")
        print("  eval_data/")
        print("    person_A/")
        print("      img1.jpg")
        print("      img2.jpg")
        print("    person_B/")
        print("      img1.jpg")
        print("      img2.jpg")
        sys.exit(1)

    evaluate(args.data)
