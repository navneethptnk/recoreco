#!/usr/bin/env python
"""
Batch Face Registration Script.

Registers faces from a structured directory into the face database.
Expected directory layout::

    data/known_faces/
        person_name_1/
            image1.jpg
            image2.jpg
        person_name_2/
            image1.png
            ...

Usage::

    python scripts/register_faces.py --faces-dir data/known_faces
"""

import sys
import os
import argparse
import logging
import time
from pathlib import Path

# Ensure project root is on sys.path so `from src.xxx` works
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
        description="Batch-register faces from a directory of known faces.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--faces-dir",
        type=str,
        default="data/known_faces",
        help="Root directory containing per-person sub-folders of face images.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Override path for the face database file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cpu').",
    )
    return parser.parse_args()


def discover_people(faces_dir: Path) -> dict:
    """Return a mapping of person_name → list of image paths."""
    people: dict = {}
    if not faces_dir.is_dir():
        logger.error("Faces directory does not exist: %s", faces_dir)
        return people

    for person_dir in sorted(faces_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        images = [
            p
            for p in sorted(person_dir.iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if images:
            people[person_dir.name] = images
        else:
            logger.warning("No images found for '%s'.", person_dir.name)

    return people


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_logging(level=config.get("logging", {}).get("level", "INFO"))

    faces_dir = Path(args.faces_dir)
    logger.info("Scanning faces directory: %s", faces_dir)

    people = discover_people(faces_dir)
    if not people:
        print("[!] No people found. Check your directory structure.")
        return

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

    db_path = args.db_path or config.get("database", {}).get("db_path", "data/face_db.pkl")
    database = FaceDatabase(db_path=db_path)

    detector.warmup()
    recognizer.warmup()

    # --- Process each person ---
    total_registered = 0
    total_failed = 0
    summary_rows: list = []

    print(f"\nFound {len(people)} identities to register.\n")
    print(f"{'Person':<25} {'Images':<10} {'Registered':<12} {'Failed':<8}")
    print("-" * 58)

    for person_name, image_paths in people.items():
        registered = 0
        failed = 0

        for img_path in image_paths:
            frame = cv2.imread(str(img_path))
            if frame is None:
                logger.warning("Cannot read image: %s", img_path)
                failed += 1
                continue

            detections = detector.detect(frame)
            if not detections:
                logger.warning("No face detected in %s", img_path)
                failed += 1
                continue

            # Pick the best detection
            best = max(detections, key=lambda d: d.confidence)
            try:
                face_crop = crop_face(frame, best.bbox)
                aligned = align_face(face_crop, landmarks=best.landmarks)
                embedding = recognizer.extract_embedding(aligned)
                database.register(person_name, embedding)
                registered += 1
            except Exception as exc:
                logger.warning("Failed to process %s: %s", img_path, exc)
                failed += 1

        total_registered += registered
        total_failed += failed
        row = f"{person_name:<25} {len(image_paths):<10} {registered:<12} {failed:<8}"
        print(row)
        summary_rows.append(row)

    # --- Save & report ---
    database.save()

    print("-" * 58)
    print(
        f"{'TOTAL':<25} {sum(len(v) for v in people.values()):<10} "
        f"{total_registered:<12} {total_failed:<8}"
    )
    print(f"\nDatabase now contains {len(database)} identities "
          f"({database.get_count()}).")
    print(f"Database saved to: {db_path}")


if __name__ == "__main__":
    main()
