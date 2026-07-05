import pytest
import numpy as np
from src.detector import FaceDetector, Detection

@pytest.fixture
def detector():
    return FaceDetector(conf_threshold=0.5, min_face_size=100)

def test_detector_initialization(detector):
    assert detector.conf_threshold == 0.5
    assert detector.min_face_size == 100

def test_detect_empty_frame(detector):
    # Empty frame should return empty list
    frame = np.array([])
    detections = detector.detect(frame)
    assert len(detections) == 0

def test_detect_no_face(detector):
    # Black image should have no faces
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert len(detections) == 0

def test_detection_properties():
    # Test the Detection dataclass properties
    det = Detection(bbox=(10, 20, 110, 120), confidence=0.9)
    assert det.width == 100
    assert det.height == 100
    assert det.area == 10000
    assert det.center == (60, 70)
