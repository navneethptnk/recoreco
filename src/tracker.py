"""
Centroid-Based Face Tracker.

Maintains persistent face IDs across video frames using centroid
distance matching with the Hungarian algorithm for optimal assignment.
Each tracked face can be associated with a recognised identity so that
recognition results carry over between frames.
"""

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment


class CentroidTracker:
    """Track faces across frames by associating centroids with IDs.

    New detections that are close enough to an existing centroid are
    assigned the same track ID; detections that cannot be matched spawn
    new tracks.  Tracks that are not matched for
    ``max_disappeared`` consecutive frames are removed.

    Attributes:
        max_disappeared: Frames before an unmatched track is dropped.
        max_distance: Maximum pixel distance for a valid match.
    """

    def __init__(
        self,
        max_disappeared: int = 30,
        max_distance: float = 75.0,
    ) -> None:
        self.next_id: int = 0
        self.objects: OrderedDict[int, np.ndarray] = OrderedDict()   # id → centroid
        self.disappeared: OrderedDict[int, int] = OrderedDict()      # id → frames missing
        self.bboxes: OrderedDict[int, Tuple] = OrderedDict()         # id → bbox

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

        # Identity mapping: track_id → (name, similarity)
        self.identities: Dict[int, Tuple[str, float]] = {}

    # ------------------------------------------------------------------
    # Registration / de-registration
    # ------------------------------------------------------------------

    def register(self, centroid: np.ndarray, bbox: Tuple) -> int:
        """Register a new tracked object.

        Args:
            centroid: ``(x, y)`` centre point of the detection.
            bbox: Bounding box associated with the detection.

        Returns:
            The unique track ID assigned to this object.
        """
        object_id = self.next_id
        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0
        self.bboxes[object_id] = bbox
        self.next_id += 1
        return object_id

    def deregister(self, object_id: int) -> None:
        """Remove a tracked object and its identity mapping."""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.bboxes[object_id]
        self.identities.pop(object_id, None)

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def update(self, detections: List) -> OrderedDict:
        """Update tracker state with new detections for the current frame.

        Args:
            detections: Iterable of detection objects. Each must expose
                ``.center`` (``np.ndarray`` with x, y) and
                ``.bbox`` (tuple ``(x1, y1, x2, y2)``).

        Returns:
            ``OrderedDict`` mapping track-IDs to their current centroids.
        """
        # ----------------------------------------------------------
        # Case 1: No detections in this frame
        # ----------------------------------------------------------
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        # Build arrays from incoming detections
        input_centroids = np.array(
            [d.center for d in detections], dtype=np.float64
        )
        input_bboxes = [d.bbox for d in detections]

        # ----------------------------------------------------------
        # Case 2: No existing tracked objects — register them all
        # ----------------------------------------------------------
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i], input_bboxes[i])
            return self.objects

        # ----------------------------------------------------------
        # Case 3: Match existing objects to new detections
        # ----------------------------------------------------------
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))

        # Pairwise Euclidean distance matrix: rows=existing, cols=new
        dist_matrix = cdist(object_centroids, input_centroids, metric="euclidean")

        # Hungarian (optimal) matching
        row_indices, col_indices = linear_sum_assignment(dist_matrix)

        used_rows: set = set()
        used_cols: set = set()

        for row, col in zip(row_indices, col_indices):
            if dist_matrix[row, col] > self.max_distance:
                continue  # too far — do not associate

            obj_id = object_ids[row]
            self.objects[obj_id] = input_centroids[col]
            self.bboxes[obj_id] = input_bboxes[col]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing objects (disappeared)
        unused_rows = set(range(len(object_ids))) - used_rows
        for row in unused_rows:
            obj_id = object_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        # Handle unmatched new detections (register)
        unused_cols = set(range(len(input_centroids))) - used_cols
        for col in unused_cols:
            self.register(input_centroids[col], input_bboxes[col])

        return self.objects

    # ------------------------------------------------------------------
    # Identity mapping
    # ------------------------------------------------------------------

    def set_identity(self, track_id: int, name: str, similarity: float) -> None:
        """Associate a track ID with a recognised identity.

        Args:
            track_id: Existing track ID.
            name: Recognised person name.
            similarity: Cosine similarity score for the match.
        """
        if track_id in self.objects:
            self.identities[track_id] = (name, similarity)

    def get_identity(self, track_id: int) -> Optional[Tuple[str, float]]:
        """Return the identity for *track_id*, or ``None`` if unset."""
        return self.identities.get(track_id)

    def get_new_tracks(self) -> List[int]:
        """Return track IDs that have not yet been identified.

        These tracks should have face recognition run on them so that
        an identity can be assigned.
        """
        return [
            tid for tid in self.objects
            if tid not in self.identities
        ]
