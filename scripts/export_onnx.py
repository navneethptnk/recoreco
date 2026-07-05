#!/usr/bin/env python
"""
ONNX Model Export & Benchmark.

Exports the YOLO face detector and FaceNet recognizer to ONNX format,
validates that ONNX outputs match the PyTorch originals, and benchmarks
inference time for both runtimes.

Usage::

    python scripts/export_onnx.py --output-dir models/onnx
"""

import sys
import os
import argparse
import logging
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from src.utils import load_config, setup_logging, ensure_dir

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export detection & recognition models to ONNX format.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/onnx",
        help="Directory to save exported ONNX files.",
    )
    parser.add_argument(
        "--benchmark-iters",
        type=int,
        default=50,
        help="Number of iterations for inference benchmarking.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device override (e.g. 'cuda', 'cpu').",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Detector export
# ------------------------------------------------------------------

def export_detector(config: dict, output_dir: Path, device: str) -> Path | None:
    """Export the YOLO face detector to ONNX.

    Returns the path to the exported file, or None on failure.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed — cannot export detector.")
        return None

    det_cfg = config.get("detector", {})
    model_path = det_cfg.get("model_path", "models/yolov8n-face.pt")

    print(f"\n[1/2] Exporting detector: {model_path}")
    try:
        model = YOLO(model_path)
        onnx_path = model.export(format="onnx", imgsz=640, simplify=True)
        # YOLO .export() typically saves alongside the .pt — copy to output_dir
        onnx_path = Path(onnx_path)
        dest = output_dir / onnx_path.name
        if onnx_path != dest:
            import shutil
            shutil.copy2(onnx_path, dest)
        print(f"      ✓ Saved to {dest}")
        return dest
    except Exception as exc:
        logger.error("Detector export failed: %s", exc)
        print(f"      ✗ Export failed: {exc}")
        return None


# ------------------------------------------------------------------
# Recognizer export
# ------------------------------------------------------------------

def export_recognizer(
    config: dict, output_dir: Path, device: str
) -> Path | None:
    """Export the FaceNet recognizer to ONNX.

    Returns the path to the exported file, or None on failure.
    """
    from src.recognizer import FaceRecognizer

    rec_cfg = config.get("recognizer", {})
    embedding_dim = rec_cfg.get("embedding_dim", 512)

    print(f"\n[2/2] Exporting recognizer (embedding_dim={embedding_dim})")

    try:
        recognizer = FaceRecognizer(
            pretrained=rec_cfg.get("pretrained", "vggface2"),
            device="cpu",  # export on CPU for portability
            embedding_dim=embedding_dim,
        )

        # Access the underlying PyTorch model
        model = recognizer._model if hasattr(recognizer, "_model") else recognizer.model
        model.eval()
        model.cpu()

        dummy_input = torch.randn(1, 3, 160, 160)
        onnx_path = output_dir / "facenet_recognizer.onnx"

        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
            opset_version=13,
            do_constant_folding=True,
        )

        print(f"      ✓ Saved to {onnx_path}")

        # --- Validate ---
        _validate_recognizer_onnx(model, onnx_path, dummy_input)

        return onnx_path

    except Exception as exc:
        logger.error("Recognizer export failed: %s", exc)
        print(f"      ✗ Export failed: {exc}")
        return None


def _validate_recognizer_onnx(
    torch_model: torch.nn.Module,
    onnx_path: Path,
    dummy_input: torch.Tensor,
) -> None:
    """Validate that ONNX output matches PyTorch output."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("      ⚠ onnxruntime not installed — skipping validation.")
        return

    # PyTorch reference
    with torch.no_grad():
        pt_output = torch_model(dummy_input).numpy()

    # ONNX Runtime
    sess = ort.InferenceSession(str(onnx_path))
    ort_output = sess.run(None, {"input": dummy_input.numpy()})[0]

    max_diff = np.max(np.abs(pt_output - ort_output))
    print(f"      Validation max diff: {max_diff:.6e}", end="  ")
    if max_diff < 1e-4:
        print("✓ PASS")
    else:
        print("⚠ WARNING — outputs diverge")


# ------------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------------

def benchmark_recognizer(
    config: dict,
    onnx_path: Path | None,
    num_iters: int,
    device: str,
) -> None:
    """Benchmark PyTorch vs ONNX Runtime inference speed for the recognizer."""
    if onnx_path is None:
        return

    print(f"\n--- Recognizer Benchmark ({num_iters} iterations) ---")

    from src.recognizer import FaceRecognizer

    rec_cfg = config.get("recognizer", {})
    recognizer = FaceRecognizer(
        pretrained=rec_cfg.get("pretrained", "vggface2"),
        device=device,
        embedding_dim=rec_cfg.get("embedding_dim", 512),
    )

    dummy_np = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)

    # PyTorch timing
    recognizer.warmup()
    start = time.perf_counter()
    for _ in range(num_iters):
        recognizer.extract_embedding(dummy_np)
    pt_elapsed = time.perf_counter() - start
    pt_per_frame = pt_elapsed / num_iters * 1000  # ms

    # ONNX Runtime timing
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed — skipping ONNX benchmark.")
        return

    sess = ort.InferenceSession(str(onnx_path))
    dummy_tensor = np.random.randn(1, 3, 160, 160).astype(np.float32)

    # Warmup
    for _ in range(5):
        sess.run(None, {"input": dummy_tensor})

    start = time.perf_counter()
    for _ in range(num_iters):
        sess.run(None, {"input": dummy_tensor})
    ort_elapsed = time.perf_counter() - start
    ort_per_frame = ort_elapsed / num_iters * 1000  # ms

    print(f"{'Runtime':<20} {'Total (s)':>12} {'Per-frame (ms)':>16}")
    print("-" * 50)
    print(f"{'PyTorch':<20} {pt_elapsed:>12.3f} {pt_per_frame:>16.2f}")
    print(f"{'ONNX Runtime':<20} {ort_elapsed:>12.3f} {ort_per_frame:>16.2f}")
    speedup = pt_per_frame / max(ort_per_frame, 1e-9)
    print(f"\nONNX speedup: {speedup:.2f}x")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_logging(level=config.get("logging", {}).get("level", "INFO"))

    device = args.device or config.get("detector", {}).get("device", "cuda")
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    print("=" * 50)
    print("        ONNX Model Export & Benchmark")
    print("=" * 50)

    det_onnx = export_detector(config, output_dir, device)
    rec_onnx = export_recognizer(config, output_dir, device)

    benchmark_recognizer(config, rec_onnx, args.benchmark_iters, device)

    print("\n" + "=" * 50)
    print("Export complete.")
    if det_onnx:
        print(f"  Detector : {det_onnx}")
    if rec_onnx:
        print(f"  Recognizer: {rec_onnx}")
    print("=" * 50)


if __name__ == "__main__":
    main()
