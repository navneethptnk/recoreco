#!/usr/bin/env python
"""
Evaluation Script for Face Detection & Recognition Quality.

Splits a labelled test directory into gallery (registration) and probe
(query) sets, then measures recognition accuracy.

Test directory structure::

    test_dir/
        person_name_1/
            img1.jpg
            img2.jpg
            ...
        person_name_2/
            ...

Usage::

    python scripts/evaluate.py --test-dir data/test_faces
"""

import sys
import os
import argparse
import logging
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np

from src.detector import FaceDetector
from src.recognizer import FaceRecognizer
from src.preprocessor import crop_face, align_face
from src.face_db import FaceDatabase
from src.utils import load_config, setup_logging

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate face recognition accuracy on a labelled dataset.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        required=True,
        help="Root directory containing per-person sub-folders of test images.",
    )
    parser.add_argument(
        "--gallery-ratio",
        type=float,
        default=0.5,
        help="Fraction of images per person used for gallery (default: 0.5).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Similarity threshold override for identification.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible gallery/probe splits.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cpu').",
    )
    return parser.parse_args()


def discover_test_data(
    test_dir: Path,
) -> Dict[str, List[Path]]:
    """Map person names to their image file paths."""
    people: Dict[str, List[Path]] = {}
    if not test_dir.is_dir():
        logger.error("Test directory does not exist: %s", test_dir)
        return people

    for person_dir in sorted(test_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        images = [
            p
            for p in sorted(person_dir.iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if len(images) >= 2:
            people[person_dir.name] = images
        else:
            logger.warning(
                "Skipping '%s': need at least 2 images, found %d.",
                person_dir.name,
                len(images),
            )

    return people


def split_gallery_probe(
    images: List[Path], gallery_ratio: float, rng: random.Random
) -> Tuple[List[Path], List[Path]]:
    """Split images into gallery and probe subsets."""
    shuffled = list(images)
    rng.shuffle(shuffled)
    split_idx = max(1, int(len(shuffled) * gallery_ratio))
    return shuffled[:split_idx], shuffled[split_idx:]


def extract_embedding_from_path(
    img_path: Path,
    detector: FaceDetector,
    recognizer: FaceRecognizer,
) -> np.ndarray | None:
    """Detect, align, and extract an embedding from an image file."""
    frame = cv2.imread(str(img_path))
    if frame is None:
        logger.warning("Cannot read image: %s", img_path)
        return None

    detections = detector.detect(frame)
    if not detections:
        logger.warning("No face detected in %s", img_path)
        return None

    best = max(detections, key=lambda d: d.confidence)
    face_crop = crop_face(frame, best.bbox)
    aligned = align_face(face_crop, landmarks=best.landmarks)
    return recognizer.extract_embedding(aligned)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_logging(level=config.get("logging", {}).get("level", "INFO"))

    rng = random.Random(args.seed)
    test_dir = Path(args.test_dir)

    people = discover_test_data(test_dir)
    if not people:
        print("[!] No valid test data found.")
        sys.exit(1)

    # --- Initialise components ---
    det_cfg = config.get("detector", {})
    device = args.device or det_cfg.get("device", "cuda")

    detector = FaceDetector(
        model_path=det_cfg.get("model_path", "models/yolov8n-face.pt"),
        device=device,
        conf_threshold=det_cfg.get("conf_threshold", 0.5),
        iou_threshold=det_cfg.get("iou_threshold", 0.4),
    )

    rec_cfg = config.get("recognizer", {})
    recognizer = FaceRecognizer(
        pretrained=rec_cfg.get("pretrained", "vggface2"),
        device=device,
        embedding_dim=rec_cfg.get("embedding_dim", 512),
    )

    threshold = args.threshold or config.get("database", {}).get("threshold", 0.65)

    detector.warmup()
    recognizer.warmup()

    # --- Build gallery & probe ---
    gallery_db = FaceDatabase(db_path=":memory:")  # temporary in-memory DB
    probe_set: List[Tuple[str, Path]] = []  # (true_name, image_path)

    print(f"\nTest directory : {test_dir}")
    print(f"Identities     : {len(people)}")
    print(f"Gallery ratio  : {args.gallery_ratio}")
    print(f"Threshold      : {threshold}")
    print()

    for name, images in people.items():
        gallery_imgs, probe_imgs = split_gallery_probe(
            images, args.gallery_ratio, rng
        )

        # Register gallery images
        for img_path in gallery_imgs:
            emb = extract_embedding_from_path(img_path, detector, recognizer)
            if emb is not None:
                gallery_db.register(name, emb)

        # Collect probe images
        for img_path in probe_imgs:
            probe_set.append((name, img_path))

    print(f"Gallery registered : {len(gallery_db)} identities")
    print(f"Probe images       : {len(probe_set)}")
    print()

    # --- Run evaluation ---
    correct = 0
    total = 0
    per_person_correct: Dict[str, int] = defaultdict(int)
    per_person_total: Dict[str, int] = defaultdict(int)
    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for true_name, img_path in probe_set:
        emb = extract_embedding_from_path(img_path, detector, recognizer)
        if emb is None:
            logger.warning("Skipping probe (no detection): %s", img_path)
            continue

        pred_name, similarity = gallery_db.identify(emb, threshold=threshold)
        total += 1
        per_person_total[true_name] += 1

        if pred_name == true_name:
            correct += 1
            per_person_correct[true_name] += 1
            true_positives += 1
        elif pred_name == "Unknown":
            false_negatives += 1
        else:
            false_positives += 1

    # --- Compute metrics ---
    rank1_accuracy = correct / max(total, 1)
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = (
        2 * precision * recall / max(precision + recall, 1e-9)
        if (precision + recall) > 0
        else 0.0
    )

    # --- Print results ---
    print("=" * 62)
    print("                    EVALUATION RESULTS")
    print("=" * 62)
    print(f"{'Metric':<30} {'Value':>10}")
    print("-" * 42)
    print(f"{'Total probes':<30} {total:>10d}")
    print(f"{'Correct (Rank-1)':<30} {correct:>10d}")
    print(f"{'Rank-1 Accuracy':<30} {rank1_accuracy:>10.4f}")
    print(f"{'Precision':<30} {precision:>10.4f}")
    print(f"{'Recall':<30} {recall:>10.4f}")
    print(f"{'F1 Score':<30} {f1:>10.4f}")
    print(f"{'True Positives':<30} {true_positives:>10d}")
    print(f"{'False Positives':<30} {false_positives:>10d}")
    print(f"{'False Negatives':<30} {false_negatives:>10d}")
    print()

    print(f"{'Person':<25} {'Probes':<10} {'Correct':<10} {'Accuracy':>10}")
    print("-" * 58)
    for name in sorted(per_person_total.keys()):
        p_total = per_person_total[name]
        p_correct = per_person_correct.get(name, 0)
        p_acc = p_correct / max(p_total, 1)
        print(f"{name:<25} {p_total:<10} {p_correct:<10} {p_acc:>10.4f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
