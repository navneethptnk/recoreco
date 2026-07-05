"""
YOLOv8 Face Detection Wrapper (ONNX Runtime).

Uses a pre-converted ONNX YOLOv8-face model to detect faces.
Completely removes PyTorch and Ultralytics dependencies for ultra-lightweight inference.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import cv2
import onnxruntime as ort
import logging

logger = logging.getLogger(__name__)

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    landmarks: Optional[np.ndarray] = None  # 5-point landmarks if available
    
    @property
    def center(self) -> Tuple[int, int]:
        return ((self.bbox[0] + self.bbox[2]) // 2, (self.bbox[1] + self.bbox[3]) // 2)
    
    @property
    def area(self) -> int:
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
    
    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]
    
    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

class FaceDetector:
    def __init__(
        self,
        model_path: str = 'models/yolov8n-face.onnx',
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        min_face_size: int = 30
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.min_face_size = min_face_size
        self.session = None
        self.input_name = ""

        try:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            logger.info("YOLO ONNX loaded with provider: %s", self.session.get_providers()[0])
        except Exception as e:
            logger.error("Failed to load YOLO ONNX model from %s: %s", model_path, e)
            logger.error("Run 'facereco-download' to fetch the models.")

    def warmup(self) -> None:
        if self.session is None:
            return
        logger.info("Warming up FaceDetector (ONNX)...")
        dummy = np.random.randn(1, 3, self.input_size, self.input_size).astype(np.float32)
        try:
            self.session.run(None, {self.input_name: dummy})
            logger.info("FaceDetector warmup complete.")
        except Exception as e:
            logger.error("Warmup failed: %s", e)

    def _preprocess(self, frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        # Letterbox resizing
        shape = frame.shape[:2]
        r = min(self.input_size / shape[0], self.input_size / shape[1])
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        
        pad_w, pad_h = (self.input_size - new_unpad[0]) / 2, (self.input_size - new_unpad[1]) / 2
        
        if shape[::-1] != new_unpad:
            frame_resized = cv2.resize(frame, new_unpad, interpolation=cv2.INTER_LINEAR)
        else:
            frame_resized = frame.copy()
            
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        
        frame_padded = cv2.copyMakeBorder(frame_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        
        # BGR to RGB, HWC to CHW
        frame_rgb = cv2.cvtColor(frame_padded, cv2.COLOR_BGR2RGB)
        tensor = frame_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = np.expand_dims(tensor, axis=0)
        
        return tensor, r, (left, top)

    def _postprocess(self, preds: np.ndarray, r: float, pad: Tuple[int, int]) -> List[Detection]:
        # preds shape: (1, 5 or 15, 8400) -> transpose to (8400, 5 or 15)
        preds = np.squeeze(preds).T
        
        # Filter by confidence
        scores = preds[:, 4]
        mask = scores > self.conf_threshold
        preds = preds[mask]
        
        if len(preds) == 0:
            return []
            
        # Get boxes (xc, yc, w, h)
        boxes = preds[:, :4]
        scores = preds[:, 4]
        
        # Convert xc, yc, w, h -> x1, y1, x2, y2
        boxes_xyxy = np.empty_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
        
        # Scale boxes back to original image
        boxes_xyxy[:, [0, 2]] -= pad[0]
        boxes_xyxy[:, [1, 3]] -= pad[1]
        boxes_xyxy /= r
        
        # NMS
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), scores.tolist(), self.conf_threshold, self.iou_threshold)
        
        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                x1, y1, x2, y2 = map(int, boxes_xyxy[i])
                conf = float(scores[i])
                
                area = (x2 - x1) * (y2 - y1)
                if area < self.min_face_size ** 2:
                    continue
                    
                # Handle landmarks if present (15 dims: 4 box + 1 conf + 10 landmarks)
                landmarks = None
                if preds.shape[1] > 5:
                    pts = preds[i, 5:15].reshape(-1, 2)
                    pts[:, 0] -= pad[0]
                    pts[:, 1] -= pad[1]
                    pts /= r
                    landmarks = pts
                    
                detections.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf, landmarks=landmarks))
                
        return detections

    def detect(self, frame: np.ndarray) -> List[Detection]:
        if self.session is None or frame is None or frame.size == 0:
            return []
            
        tensor, r, pad = self._preprocess(frame)
        outs = self.session.run(None, {self.input_name: tensor})
        return self._postprocess(outs[0], r, pad)
