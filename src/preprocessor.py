"""
Face preprocessing utilities.

Provides functions for cropping, aligning, and preparing face images
for downstream recognition models (e.g. FaceNet / InceptionResnetV1).
"""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Minimum crop size (in pixels) below which a face is considered too small
# to produce a useful embedding.
_MIN_CROP_SIZE: int = 10


def crop_face(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    margin: float = 0.2,
) -> np.ndarray:
    """Crop a face region from *frame* with an extra margin.

    The margin is expressed as a fraction of the face width / height
    and is added symmetrically on all four sides.  The resulting
    rectangle is clamped to the frame boundaries so the crop is always
    valid.

    Args:
        frame: Full BGR image as a numpy array (H, W, 3).
        bbox: Face bounding box ``(x1, y1, x2, y2)`` in pixel coords.
        margin: Fractional margin to add around the face.  ``0.2`` means
                20 % of the face dimension is added on *each* side.

    Returns:
        A BGR numpy array containing the cropped (and margin-expanded)
        face region.

    Raises:
        ValueError: If the resulting crop is degenerate (zero area).
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1

    # Compute pixel margins
    margin_w = int(w * margin)
    margin_h = int(h * margin)

    # Expand and clamp to frame boundaries
    img_h, img_w = frame.shape[:2]
    x1 = max(0, x1 - margin_w)
    y1 = max(0, y1 - margin_h)
    x2 = min(img_w, x2 + margin_w)
    y2 = min(img_h, y2 + margin_h)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0 or crop.shape[0] < _MIN_CROP_SIZE or crop.shape[1] < _MIN_CROP_SIZE:
        raise ValueError(
            f"Face crop is too small or empty: shape={crop.shape}, "
            f"bbox={bbox}, margin={margin}"
        )

    return crop.copy()


def align_face(
    face: np.ndarray,
    landmarks: Optional[np.ndarray] = None,
    target_size: Tuple[int, int] = (160, 160),
) -> np.ndarray:
    """Align a face crop using 5-point landmarks (if available).

    When landmarks are provided the function computes a similarity
    (rotation + uniform scale) transform that places the two eye
    centres on a horizontal line at a canonical vertical position,
    then crops / resizes to *target_size*.

    If landmarks are ``None`` the face is simply resized.

    Args:
        face: BGR face crop as a numpy array.
        landmarks: Optional array of shape ``(5, 2)`` with landmark
                   coordinates in the order:
                   ``[left_eye, right_eye, nose, mouth_left, mouth_right]``.
                   Coordinates should be **relative to the crop** (i.e.
                   already adjusted for any preceding ``crop_face`` call).
        target_size: Output size ``(H, W)``.

    Returns:
        An aligned (and resized) BGR numpy array of shape
        ``(target_size[0], target_size[1], 3)``.
    """
    if face is None or face.size == 0:
        logger.warning("align_face() received an empty image; returning as-is.")
        return np.zeros((*target_size, 3), dtype=np.uint8)

    if landmarks is None or landmarks.shape[0] < 2:
        # No usable landmarks — plain resize
        return cv2.resize(
            face,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    # ---- Landmark-based alignment ----
    left_eye = landmarks[0].astype(np.float64)   # (x, y)
    right_eye = landmarks[1].astype(np.float64)  # (x, y)

    # Desired eye positions in the aligned output
    # Place eyes at ~35 % from top, 30 % and 70 % from left.
    desired_left_eye = (0.30 * target_size[1], 0.35 * target_size[0])
    desired_right_eye = (0.70 * target_size[1], 0.35 * target_size[0])

    # Compute rotation angle to make the eye line horizontal
    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    angle_deg = float(np.degrees(np.arctan2(dy, dx)))

    # Distance between the two eyes in source and destination
    dist_src = float(np.hypot(dx, dy))
    dist_dst = desired_right_eye[0] - desired_left_eye[0]

    if dist_src < 1e-6:
        # Eyes overlap — cannot align; just resize
        logger.debug("Eye landmarks overlap; skipping alignment.")
        return cv2.resize(
            face,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    scale = dist_dst / dist_src

    # Centre of rotation = midpoint between the two eyes
    eye_center = (
        (left_eye[0] + right_eye[0]) / 2.0,
        (left_eye[1] + right_eye[1]) / 2.0,
    )

    # 2×3 rotation matrix (with scale)
    rot_mat = cv2.getRotationMatrix2D(eye_center, angle_deg, scale)

    # Adjust the translation so the eye midpoint lands at the desired
    # midpoint in the output image.
    desired_center_x = (desired_left_eye[0] + desired_right_eye[0]) / 2.0
    desired_center_y = (desired_left_eye[1] + desired_right_eye[1]) / 2.0
    rot_mat[0, 2] += desired_center_x - eye_center[0]
    rot_mat[1, 2] += desired_center_y - eye_center[1]

    aligned = cv2.warpAffine(
        face,
        rot_mat,
        (target_size[1], target_size[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return aligned


def preprocess_for_recognition(
    face: np.ndarray,
    target_size: Tuple[int, int] = (160, 160),
) -> "torch.Tensor":
    """Prepare a BGR face crop for the FaceNet recognition model.

    Pipeline:
      1. Resize to *target_size*.
      2. BGR → RGB.
      3. uint8 → float32, scale to ``[0, 1]``.
      4. Normalise to ``[-1, 1]`` via ``(x - 0.5) / 0.5``.
      5. Transpose to ``(C, H, W)``.

    Args:
        face: BGR face crop as a numpy array.
        target_size: Desired spatial dimensions ``(H, W)``.

    Returns:
        A ``torch.Tensor`` of shape ``(3, H, W)`` in ``[-1, 1]``,
        ready for ``InceptionResnetV1``.

    Raises:
        ValueError: If *face* is empty or not a 3-channel image.
    """
    import torch  # import only where needed

    if face is None or face.size == 0:
        raise ValueError("Cannot preprocess an empty face image.")
    if face.ndim != 3 or face.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel BGR image, got shape {face.shape}."
        )

    resized = cv2.resize(
        face,
        (target_size[1], target_size[0]),
        interpolation=cv2.INTER_LINEAR,
    )

    # BGR → RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalise to [-1, 1]
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5

    # (H, W, C) → (C, H, W)
    arr = np.transpose(arr, (2, 0, 1))

    return torch.from_numpy(arr)
