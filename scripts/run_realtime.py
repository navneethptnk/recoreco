#!/usr/bin/env python
"""
Real-Time Webcam Face Recognition.

Entry point that configures and launches the FaceRecognitionPipeline
for live camera input.

Usage::

    python scripts/run_realtime.py
    python scripts/run_realtime.py --camera 1 --device cpu
    python scripts/run_realtime.py --config configs/config.yaml --camera rtsp://...
"""

import sys
import os
import argparse
import logging

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import FaceRecognitionPipeline
from src.utils import load_config, setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time face recognition from a webcam or video stream.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help=(
            "Camera source. An integer for a local webcam index (e.g. 0, 1) "
            "or a string for an RTSP / video URL. Overrides config value."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cpu').",
    )
    return parser.parse_args()


def _parse_camera_source(raw: str):
    """Return an int if *raw* looks like an integer, otherwise return as-is."""
    try:
        return int(raw)
    except (ValueError, TypeError):
        return raw


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_logging(level=config.get("logging", {}).get("level", "INFO"))

    # --- Apply CLI overrides ---
    if args.camera is not None:
        config.setdefault("pipeline", {})["camera"] = _parse_camera_source(args.camera)

    if args.device is not None:
        config.setdefault("detector", {})["device"] = args.device
        config.setdefault("recognizer", {})["device"] = args.device

    logger.info("Starting real-time face recognition pipeline …")

    with FaceRecognitionPipeline(config) as pipeline:
        pipeline.start()


if __name__ == "__main__":
    main()
