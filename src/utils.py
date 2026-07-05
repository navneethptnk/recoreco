"""
Utility Functions.

Provides configuration loading, logging setup, a rolling FPS counter,
and OpenCV drawing helpers used by the real-time facial recognition
pipeline.
"""

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Colour palette — modern, visually distinct (BGR for OpenCV)
# ──────────────────────────────────────────────────────────────────────
COLORS: List[Tuple[int, int, int]] = [
    (0, 255, 127),    # Spring Green
    (255, 191, 0),    # Deep Sky Blue (BGR)
    (147, 20, 255),   # Deep Pink
    (0, 215, 255),    # Gold
    (250, 206, 135),  # Light Sky Blue
    (0, 165, 255),    # Orange
    (128, 0, 128),    # Purple
    (0, 255, 255),    # Yellow
    (180, 105, 255),  # Hot Pink
    (19, 69, 139),    # Saddle Brown
]

# Colour used for unknown / unrecognised faces
_UNKNOWN_COLOR: Tuple[int, int, int] = (0, 0, 255)  # Red in BGR

# Default config values — merged with the YAML file on load
_DEFAULT_CONFIG: dict = {
    "device": "cuda",
    "detection": {
        "model_path": "models/yolov8n-face.pt",
        "confidence_threshold": 0.5,
        "iou_threshold": 0.45,
        "input_size": 640,
        "max_detections": 20,
    },
    "recognition": {
        "pretrained": "vggface2",
        "embedding_dim": 512,
        "similarity_threshold": 0.65,
        "input_size": 160,
    },
    "pipeline": {
        "camera_source": 0,
        "frame_skip": 3,
        "display_fps": True,
        "display_width": 0,
        "display_height": 0,
        "max_queue_size": 2,
    },
    "tracker": {
        "max_disappeared": 30,
        "max_distance": 75,
    },
    "database": {
        "path": "data/face_db.pkl",
        "known_faces_dir": "data/known_faces",
        "embeddings_per_person": 10,
    },
    "preprocessing": {
        "face_margin": 0.2,
        "min_face_size": 30,
    },
    "logging": {
        "level": "INFO",
        "log_file": "",
    },
}


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base*, returning a new dict."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load a YAML configuration file and merge with sensible defaults.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary with all keys guaranteed to exist
        (defaults are filled in for any missing values).
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning(
            "Config file '%s' not found — using built-in defaults", config_path
        )
        return _DEFAULT_CONFIG.copy()

    try:
        with open(path, "r", encoding="utf-8") as fh:
            user_config = yaml.safe_load(fh) or {}
        config = _deep_merge(_DEFAULT_CONFIG, user_config)
        logger.info("Configuration loaded from '%s'", config_path)
        return config
    except yaml.YAMLError:
        logger.exception("Failed to parse config '%s' — using defaults", config_path)
        return _DEFAULT_CONFIG.copy()
    except OSError:
        logger.exception("Failed to read config '%s' — using defaults", config_path)
        return _DEFAULT_CONFIG.copy()


# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_file: str = "") -> None:
    """Configure Python logging with a console handler and optional file.

    Args:
        level: Logging level name (e.g. ``"INFO"``, ``"DEBUG"``).
        log_file: If non-empty, also write logs to this file path.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"
    datefmt = "%H:%M:%S"

    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Avoid adding duplicate handlers on repeated calls
    if not root.handlers:
        console = logging.StreamHandler()
        console.setLevel(numeric_level)
        console.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(console)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(file_handler)
        logger.info("Logging to file: %s", log_path)


# ──────────────────────────────────────────────────────────────────────
# FPS Counter
# ──────────────────────────────────────────────────────────────────────

class FPSCounter:
    """Rolling FPS counter using a fixed-size window of timestamps.

    Args:
        avg_frames: Number of frames over which to average the FPS.
    """

    def __init__(self, avg_frames: int = 30) -> None:
        self._timestamps: deque = deque(maxlen=avg_frames)

    def tick(self) -> float:
        """Record a frame timestamp and return the current average FPS.

        Call this once per frame.
        """
        self._timestamps.append(time.perf_counter())
        return self.get_fps()

    def get_fps(self) -> float:
        """Return the current average FPS without recording a new tick."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


# ──────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────

def get_color(track_id: int) -> Tuple[int, int, int]:
    """Return a palette colour for the given track ID (cycling)."""
    return COLORS[track_id % len(COLORS)]


def _draw_label(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float = 0.55,
    thickness: int = 1,
    padding: int = 4,
) -> None:
    """Draw *text* with a semi-transparent background rectangle.

    Modifies *frame* in-place.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin

    # Background rectangle
    bg_x1 = x
    bg_y1 = y - th - 2 * padding
    bg_x2 = x + tw + 2 * padding
    bg_y2 = y

    # Clamp to frame boundaries
    bg_y1 = max(bg_y1, 0)
    bg_x2 = min(bg_x2, frame.shape[1])

    # Semi-transparent overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, dst=frame)

    # Text
    text_x = x + padding
    text_y = y - padding
    cv2.putText(
        frame, text, (text_x, text_y), font, font_scale,
        (255, 255, 255), thickness, cv2.LINE_AA,
    )


def draw_detections(
    frame: np.ndarray,
    detections: list,
    identities: Dict[int, Tuple[str, float]],
    fps: float = 0.0,
    show_fps: bool = True,
) -> np.ndarray:
    """Annotate a frame with bounding boxes, names, and FPS overlay.

    Args:
        frame: BGR image (will **not** be modified — a copy is made).
        detections: Iterable of detection-like objects. Each must expose
            ``.bbox`` (``(x1, y1, x2, y2)``), ``.track_id`` (``int``),
            and optionally ``.confidence`` (``float``).
        identities: Mapping of ``track_id → (name, similarity)``.
        fps: Current frames-per-second to display.
        show_fps: Whether to render the FPS counter.

    Returns:
        Annotated copy of the input frame.
    """
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        track_id: int = getattr(det, "track_id", 0)
        confidence: float = getattr(det, "confidence", 0.0)

        identity = identities.get(track_id)
        if identity is not None:
            name, similarity = identity
        else:
            name, similarity = "Unknown", 0.0

        is_unknown = name == "Unknown"
        color = _UNKNOWN_COLOR if is_unknown else get_color(track_id)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label: "Name (0.85)" or "Unknown"
        if is_unknown:
            label = "Unknown"
        else:
            label = f"{name} ({similarity:.2f})"

        _draw_label(annotated, label, (x1, y1), color)

    # FPS overlay (top-left)
    if show_fps and fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        _draw_label(
            annotated,
            fps_text,
            (10, 30),
            (50, 50, 50),
            font_scale=0.6,
            thickness=2,
            padding=5,
        )

    return annotated


def draw_registration_ui(
    frame: np.ndarray,
    detection: Any,
    name: str = "",
) -> np.ndarray:
    """Draw a registration overlay highlighting a face for enrolment.

    Args:
        frame: BGR image (will not be modified).
        detection: Detection object with ``.bbox``.
        name: The name currently being entered (may be empty).

    Returns:
        Annotated copy of the frame.
    """
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Darken everything outside the selected face
    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, dst=annotated)

    # Highlight the face region
    x1, y1, x2, y2 = (int(v) for v in detection.bbox)

    # Restore original brightness inside the bounding box
    annotated[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

    # Accent border
    accent = (0, 255, 127)  # Spring Green
    cv2.rectangle(annotated, (x1, y1), (x2, y2), accent, 3)

    # Corner accents for a modern look
    corner_len = min(20, (x2 - x1) // 3, (y2 - y1) // 3)
    for cx, cy, dx, dy in [
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(annotated, (cx, cy), (cx + dx * corner_len, cy), accent, 4)
        cv2.line(annotated, (cx, cy), (cx, cy + dy * corner_len), accent, 4)

    # Instructions
    instructions = [
        "REGISTER NEW FACE",
        f"Name: {name if name else '(type name + Enter)'}",
        "Press [ESC] to cancel",
    ]
    y_offset = h - 30 * len(instructions) - 10
    for i, line in enumerate(instructions):
        text_y = y_offset + i * 30
        _draw_label(
            annotated,
            line,
            (10, text_y),
            accent if i == 0 else (80, 80, 80),
            font_scale=0.65,
            thickness=1 if i > 0 else 2,
            padding=6,
        )

    return annotated


def ensure_dir(path: str) -> Path:
    """Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path to ensure.

    Returns:
        ``Path`` object for the directory.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
