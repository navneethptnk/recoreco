"""
FaceNet Embedding Extractor (ONNX Runtime).

Uses a pre-converted ONNX FaceNet model to extract 512-dimensional 
face embeddings. Completely removes the PyTorch dependency for ultra-lightweight
and fast inference.
"""

import logging
from typing import List, Tuple
import numpy as np
import cv2
import onnxruntime as ort
from scipy.spatial.distance import cosine

logger = logging.getLogger(__name__)

class FaceRecognizer:
    def __init__(
        self,
        model_path: str = "models/facenet.onnx",
        embedding_dim: int = 512,
        input_size: int = 160
    ):
        self.embedding_dim = embedding_dim
        self.input_size = input_size
        self.model_path = model_path
        self.session = None

        try:
            # Try loading with CUDA if available, fallback to CPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            active_provider = self.session.get_providers()[0]
            logger.info("FaceNet ONNX loaded with provider: %s", active_provider)
            self.input_name = self.session.get_inputs()[0].name
            
            # Check expected input shape
            input_shape = self.session.get_inputs()[0].shape
            logger.debug("FaceNet expected input shape: %s", input_shape)
        except Exception as e:
            logger.error("Failed to load FaceNet ONNX model from %s: %s", model_path, e)
            logger.error("Run 'facereco-download' to fetch the models.")

    def warmup(self) -> None:
        if self.session is None:
            return
        logger.info("Warming up FaceRecognizer (ONNX)...")
        # NCHW format
        dummy = np.random.randn(1, 3, self.input_size, self.input_size).astype(np.float32)
        try:
            self.session.run(None, {self.input_name: dummy})
        except Exception as e:
            # Maybe the model expects NHWC?
            logger.warning("NCHW failed, trying NHWC for warmup...")
            dummy = np.random.randn(1, self.input_size, self.input_size, 3).astype(np.float32)
            self.session.run(None, {self.input_name: dummy})
            self._is_nhwc = True
        else:
            self._is_nhwc = False
        logger.info("FaceRecognizer warmup complete.")

    @staticmethod
    def _preprocess_face(face: np.ndarray, target_size: Tuple[int, int], is_nhwc: bool = False) -> np.ndarray:
        # Resize
        face_resized = cv2.resize(face, target_size)
        # BGR -> RGB
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        # Normalize to [-1, 1]
        face_norm = (face_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        
        if is_nhwc:
            # Shape: (H, W, C)
            return face_norm
        else:
            # Shape: (C, H, W)
            return np.transpose(face_norm, (2, 0, 1))

    def extract_embedding(self, face: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise RuntimeError("ONNX model not loaded.")
        if face is None or face.size == 0:
            raise ValueError("Empty face image provided.")

        tensor = self._preprocess_face(face, (self.input_size, self.input_size), getattr(self, '_is_nhwc', False))
        # Add batch dim
        batch = np.expand_dims(tensor, axis=0)

        outs = self.session.run(None, {self.input_name: batch})
        embedding = outs[0][0]  # First batch item

        # L2 Normalize
        norm = np.linalg.norm(embedding)
        if norm > 1e-10:
            embedding = embedding / norm

        return embedding.astype(np.float32)

    def extract_embeddings_batch(self, faces: List[np.ndarray]) -> List[np.ndarray]:
        if not faces:
            return []
        if self.session is None:
            return [np.zeros(self.embedding_dim, dtype=np.float32) for _ in faces]

        tensors = [
            self._preprocess_face(f, (self.input_size, self.input_size), getattr(self, '_is_nhwc', False))
            for f in faces
        ]
        batch = np.stack(tensors)

        outs = self.session.run(None, {self.input_name: batch})
        embeddings = outs[0]

        # L2 Normalize batch
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = np.divide(embeddings, norms, out=embeddings, where=norms>1e-10)

        return list(embeddings.astype(np.float32))

    @staticmethod
    def compare(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        return 1.0 - cosine(embedding1, embedding2)
