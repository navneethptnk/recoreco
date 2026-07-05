#!/usr/bin/env python
"""
Video File Face Recognition.

Processes a pre-recorded video through the face recognition pipeline,
optionally writing annotated output and displaying results.

Usage::

    python scripts/run_video.py --input video.mp4
    python scripts/run_video.py --input video.mp4 --output out.mp4 --no-display
"""

import sys
import os
import argparse
import logging
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2

from src.pipeline import FaceRecognitionPipeline
from src.utils import load_config, setup_logging, ensure_dir

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run face recognition on a video file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to the output annotated video file.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable the live display window (useful for headless processing).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cpu').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_logging(level=config.get("logging", {}).get("level", "INFO"))

    if args.device is not None:
        config.setdefault("detector", {})["device"] = args.device
        config.setdefault("recognizer", {})["device"] = args.device

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"[ERROR] Input video not found: {input_path}")
        sys.exit(1)

    # --- Open input video ---
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {input_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Input : {input_path}")
    print(f"Frames: {total_frames}  |  FPS: {fps_video:.1f}  |  Size: {width}x{height}")

    # --- Optional output writer ---
    writer: cv2.VideoWriter = None  # type: ignore[assignment]
    if args.output:
        out_path = Path(args.output)
        ensure_dir(out_path.parent)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_video, (width, height))
        if not writer.isOpened():
            print(f"[ERROR] Cannot create output video: {out_path}")
            sys.exit(1)
        print(f"Output: {out_path}")

    # --- Optional tqdm progress bar ---
    try:
        from tqdm import tqdm
        progress = tqdm(total=total_frames, desc="Processing", unit="frame")
    except ImportError:
        progress = None
        logger.info("tqdm not installed — progress bar disabled.")

    # --- Build pipeline (no threaded capture needed) ---
    pipeline = FaceRecognitionPipeline(config)

    # Warmup
    pipeline._detector.warmup()
    pipeline._recognizer.warmup()

    # --- Process frames ---
    frame_idx = 0
    start_time = time.time()
    identities_seen: set = set()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, results = pipeline.process_frame(frame)

            for r in results:
                if r["name"] != "Unknown":
                    identities_seen.add(r["name"])

            if writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Video Processing", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Quit requested during video processing.")
                    break

            frame_idx += 1
            if progress is not None:
                progress.update(1)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        if progress is not None:
            progress.close()
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        pipeline.stop()

    elapsed = time.time() - start_time

    # --- Summary ---
    print("\n=== Processing Summary ===")
    print(f"Frames processed : {frame_idx}/{total_frames}")
    print(f"Elapsed time     : {elapsed:.1f}s")
    print(f"Average FPS      : {frame_idx / max(elapsed, 1e-6):.1f}")
    print(f"Identities seen  : {sorted(identities_seen) if identities_seen else 'None'}")
    if args.output:
        print(f"Output saved to  : {args.output}")


if __name__ == "__main__":
    main()
