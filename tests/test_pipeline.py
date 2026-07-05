import pytest
import numpy as np
from src.tracker import CentroidTracker
from src.detector import Detection

def test_tracker_initialization():
    tracker = CentroidTracker(max_disappeared=5, max_distance=50.0)
    assert tracker.max_disappeared == 5
    assert tracker.max_distance == 50.0
    assert len(tracker.objects) == 0

def test_tracker_register():
    tracker = CentroidTracker()
    # Dummy detections
    det1 = Detection(bbox=(10, 10, 50, 50), confidence=0.9)
    det2 = Detection(bbox=(100, 100, 150, 150), confidence=0.8)
    
    objects = tracker.update([det1, det2])
    
    # Should register two new objects
    assert len(objects) == 2
    assert 0 in objects
    assert 1 in objects

def test_tracker_update_existing():
    tracker = CentroidTracker(max_distance=100.0)
    
    # Frame 1
    det1 = Detection(bbox=(10, 10, 50, 50), confidence=0.9)
    tracker.update([det1])
    assert len(tracker.objects) == 1
    assert 0 in tracker.objects
    
    # Frame 2: slightly moved
    det1_moved = Detection(bbox=(12, 12, 52, 52), confidence=0.9)
    tracker.update([det1_moved])
    
    # Should track the same object
    assert len(tracker.objects) == 1
    assert 0 in tracker.objects
    
    # Frame 3: Object disappeared
    tracker.update([])
    assert tracker.disappeared[0] == 1
    
    # Frame N: Object exceeds max_disappeared
    tracker.max_disappeared = 2
    tracker.update([])
    tracker.update([])
    
    # Should be deregistered
    assert len(tracker.objects) == 0
