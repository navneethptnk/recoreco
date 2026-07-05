"""
Real-Time Face Recognition Pipeline Orchestrator.

Ties together face detection, recognition, tracking, and database
components into a unified real-time processing pipeline with threaded
camera capture and interactive controls.
"""

import cv2
import threading
import queue
import logging
import time
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any

from src.detector import FaceDetector, Detection
from src.recognizer import FaceRecognizer
from src.preprocessor import crop_face, align_face, preprocess_for_recognition
from src.face_db import FaceDatabase
from src.tracker import CentroidTracker
from src.utils import load_config, FPSCounter, draw_detections, ensure_dir

logger = logging.getLogger(__name__)


class FaceRecognitionPipeline:
    """Orchestrates real-time face detection, recognition, and tracking.

    This pipeline manages a threaded camera capture loop, runs face detection
    on every frame, tracks detected faces across frames, and performs
    recognition on new or unidentified tracks at configurable intervals.

    Supports interactive keyboard controls for quitting, taking screenshots,
    and registering new faces on-the-fly.

    Args:
        config: Configuration dictionary (typically loaded from config.yaml).
    """

    def __init__(self, config: dict) -> None:
        self._config = config

        # --- Component initialization ---
        det_cfg = config.get("detector", {})
        self._detector = FaceDetector(
            model_path=det_cfg.get("model_path", "models/yolov8n-face.pt"),
            device=det_cfg.get("device", "cuda"),
            conf_threshold=det_cfg.get("conf_threshold", 0.5),
            iou_threshold=det_cfg.get("iou_threshold", 0.4),
        )

        rec_cfg = config.get("recognizer", {})
        self._recognizer = FaceRecognizer(
            pretrained=rec_cfg.get("pretrained", "vggface2"),
            device=rec_cfg.get("device", "cuda"),
            embedding_dim=rec_cfg.get("embedding_dim", 512),
        )

        db_cfg = config.get("database", {})
        self._database = FaceDatabase(
            db_path=db_cfg.get("db_path", "data/face_db.pkl"),
        )

        trk_cfg = config.get("tracker", {})
        self._tracker = CentroidTracker(
            max_disappeared=trk_cfg.get("max_disappeared", 30),
            max_distance=trk_cfg.get("max_distance", 75.0),
        )

        self._fps_counter = FPSCounter()

        # --- Pipeline settings ---
        pipeline_cfg = config.get("pipeline", {})
        self._frame_skip = pipeline_cfg.get("recognition_frame_skip", 5)
        self._queue_size = pipeline_cfg.get("queue_size", 2)
        self._camera_source = pipeline_cfg.get("camera", 0)
        self._screenshot_dir = Path(pipeline_cfg.get("screenshot_dir", "outputs/screenshots"))
        self._recognition_threshold = db_cfg.get("threshold", 0.65)

        # --- Internal state ---
        self._frame_queue: queue.Queue = queue.Queue(maxsize=self._queue_size)
        self._cap: Optional[cv2.VideoCapture] = None
        self._capture_thread_handle: Optional[threading.Thread] = None
        self._running = False
        self._frame_count = 0
        self._recognized_tracks: set = set()

        logger.info("FaceRecognitionPipeline initialized.")

    # ------------------------------------------------------------------
    # Capture thread
    # ------------------------------------------------------------------

    def _capture_thread(self) -> None:
        """Daemon thread that continuously reads frames from the camera.

        Drops old frames when the queue is full to keep latency low.
        """
        logger.debug("Capture thread started.")
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                logger.warning("Camera not available, capture thread exiting.")
                break

            ret, frame = self._cap.read()
            if not ret:
                logger.warning("Failed to read frame from camera.")
                time.sleep(0.01)
                continue

            # Non-blocking put — drop the oldest frame if full
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._frame_queue.put_nowait(frame)
            except queue.Full:
                pass

        logger.debug("Capture thread stopped.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the real-time processing loop.

        Opens the camera, warms up models, spawns the capture thread,
        and enters the main detection → tracking → recognition loop.
        """
        # Open camera
        self._cap = cv2.VideoCapture(self._camera_source)
        if not self._cap.isOpened():
            logger.error(
                "Cannot open camera source: %s. Aborting.", self._camera_source
            )
            print(f"[ERROR] Cannot open camera source: {self._camera_source}")
            return

        logger.info("Camera opened: source=%s", self._camera_source)

        # Warmup models
        logger.info("Warming up detector …")
        self._detector.warmup()
        logger.info("Warming up recognizer …")
        self._recognizer.warmup()
        logger.info("Models warmed up.")

        # Start capture thread
        self._running = True
        self._capture_thread_handle = threading.Thread(
            target=self._capture_thread, daemon=True
        )
        self._capture_thread_handle.start()

        print("=== Face Recognition Pipeline Running ===")
        print("Controls:  [q] Quit  |  [s] Screenshot  |  [r] Register face")
        print("=" * 42)

        try:
            self._main_loop()
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self.stop()

    def _main_loop(self) -> None:
        """Core processing loop."""
        while self._running:
            # --- Grab frame ---
            try:
                frame = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            self._frame_count += 1

            # --- Detect faces ---
            detections: List[Detection] = self._detector.detect(frame)

            # --- Update tracker ---
            tracked_objects = self._tracker.update(detections)

            # --- Recognition pass ---
            new_tracks = self._tracker.get_new_tracks()
            tracks_needing_recognition: List[int] = []

            for tid in tracked_objects.keys():
                if tid in new_tracks or tid not in self._recognized_tracks:
                    tracks_needing_recognition.append(tid)
                elif self._frame_count % self._frame_skip == 0:
                    # Periodic re-identification for existing tracks
                    identity = self._tracker.get_identity(tid)
                    if identity is None or identity[0] == "Unknown":
                        tracks_needing_recognition.append(tid)

            if tracks_needing_recognition:
                self._recognize_faces(frame, detections, tracks_needing_recognition)

            # --- Build identity map for drawing ---
            identities: Dict[int, Tuple[str, float]] = {}
            for tid in tracked_objects.keys():
                identity = self._tracker.get_identity(tid)
                if identity is not None:
                    identities[tid] = identity
                else:
                    identities[tid] = ("Unknown", 0.0)

            # --- Draw annotations ---
            fps = self._fps_counter.tick()
            annotated = draw_detections(
                frame, detections, identities, fps=fps, show_fps=True
            )

            # --- Display ---
            window_title = f"Face Recognition | FPS: {fps:.1f}"
            cv2.imshow(window_title, annotated)

            # --- Keyboard handling ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit requested.")
                self._running = False
            elif key == ord("s"):
                self._save_screenshot(annotated)
            elif key == ord("r"):
                self._handle_registration(frame)

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Process a single frame through the full pipeline.

        Useful for offline video processing or single-image mode.

        Args:
            frame: BGR image as a NumPy array.

        Returns:
            A tuple of (annotated_frame, results) where *results* is a list
            of dicts with keys ``track_id``, ``bbox``, ``name``, ``similarity``.
        """
        self._frame_count += 1

        # Detect
        detections: List[Detection] = self._detector.detect(frame)

        # Track
        tracked_objects = self._tracker.update(detections)

        # Recognize new / unidentified tracks
        new_tracks = self._tracker.get_new_tracks()
        tracks_needing_recognition = []
        for tid in tracked_objects.keys():
            if tid in new_tracks or tid not in self._recognized_tracks:
                tracks_needing_recognition.append(tid)
            elif self._frame_count % self._frame_skip == 0:
                identity = self._tracker.get_identity(tid)
                if identity is None or identity[0] == "Unknown":
                    tracks_needing_recognition.append(tid)

        if tracks_needing_recognition:
            self._recognize_faces(frame, detections, tracks_needing_recognition)

        # Collect results
        identities: Dict[int, Tuple[str, float]] = {}
        results: List[Dict[str, Any]] = []
        for tid in tracked_objects.keys():
            identity = self._tracker.get_identity(tid)
            name, sim = identity if identity else ("Unknown", 0.0)
            identities[tid] = (name, sim)
            bbox = self._tracker.bboxes.get(tid)
            results.append(
                {
                    "track_id": tid,
                    "bbox": bbox,
                    "name": name,
                    "similarity": sim,
                }
            )

        # Draw
        fps = self._fps_counter.tick()
        annotated = draw_detections(
            frame, detections, identities, fps=fps, show_fps=True
        )

        return annotated, results

    def stop(self) -> None:
        """Stop the pipeline, release resources, and save the database."""
        logger.info("Stopping pipeline …")
        self._running = False

        if self._capture_thread_handle is not None:
            self._capture_thread_handle.join(timeout=3.0)
            self._capture_thread_handle = None

        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
            self._cap = None

        cv2.destroyAllWindows()

        # Persist database
        try:
            self._database.save()
            logger.info("Face database saved.")
        except Exception as exc:
            logger.error("Failed to save database: %s", exc)

        logger.info("Pipeline stopped.")

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "FaceRecognitionPipeline":
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _recognize_faces(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        track_ids: List[int],
    ) -> None:
        """Crop, embed, and identify faces for the given track IDs.

        Updates the internal tracker with identity mappings.
        """
        for tid in track_ids:
            bbox = self._tracker.bboxes.get(tid)
            if bbox is None:
                continue

            try:
                face_crop = crop_face(frame, bbox)
                aligned = align_face(face_crop)
                embedding = self._recognizer.extract_embedding(aligned)
                name, similarity = self._database.identify(
                    embedding, threshold=self._recognition_threshold
                )
                self._tracker.set_identity(tid, name, similarity)
                self._recognized_tracks.add(tid)

                if name != "Unknown":
                    logger.debug(
                        "Track %d identified as '%s' (sim=%.3f)",
                        tid,
                        name,
                        similarity,
                    )
            except Exception as exc:
                logger.warning("Recognition failed for track %d: %s", tid, exc)

    def _handle_registration(self, frame: np.ndarray) -> None:
        """Interactive face registration mode.

        Detects a face in the current frame, prompts the user for a name,
        then captures multiple embeddings while asking the user to shift
        slightly between captures.
        """
        print("\n--- Face Registration Mode ---")

        detections = self._detector.detect(frame)
        if not detections:
            print("[!] No face detected in the current frame. Aborting.")
            return

        # Use the highest-confidence detection
        detections.sort(key=lambda d: d.confidence, reverse=True)
        best = detections[0]

        name = input("Enter name for the detected face: ").strip()
        if not name:
            print("[!] Empty name, registration cancelled.")
            return

        num_samples = 5
        print(
            f"Capturing {num_samples} embeddings. Please shift your face slightly "
            "between captures …"
        )

        registered = 0
        for i in range(num_samples):
            try:
                current_frame = self._frame_queue.get(timeout=2.0)
            except queue.Empty:
                current_frame = frame

            dets = self._detector.detect(current_frame)
            if not dets:
                print(f"  Sample {i + 1}: no face detected, skipping.")
                continue

            dets.sort(key=lambda d: d.confidence, reverse=True)
            face_crop = crop_face(current_frame, dets[0].bbox)
            aligned = align_face(face_crop)
            embedding = self._recognizer.extract_embedding(aligned)
            self._database.register(name, embedding)
            registered += 1
            print(f"  Sample {i + 1}/{num_samples} captured.")
            time.sleep(0.5)  # brief pause between captures

        self._database.save()
        print(
            f"[✓] Registered '{name}' with {registered}/{num_samples} embeddings.\n"
        )
        logger.info("Registered '%s' with %d embeddings.", name, registered)

    def _save_screenshot(self, frame: np.ndarray) -> None:
        """Save the current annotated frame as a screenshot."""
        ensure_dir(self._screenshot_dir)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filepath = self._screenshot_dir / f"screenshot_{timestamp}.jpg"
        cv2.imwrite(str(filepath), frame)
        print(f"[✓] Screenshot saved to {filepath}")
        logger.info("Screenshot saved: %s", filepath)
