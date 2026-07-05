import pytest
import numpy as np
from src.recognizer import FaceRecognizer

@pytest.fixture
def recognizer():
    return FaceRecognizer()

def test_recognizer_initialization(recognizer):
    assert recognizer.embedding_dim == 512

def test_preprocess_face():
    # Test the static preprocessing method
    face = np.zeros((100, 100, 3), dtype=np.uint8)
    # White square
    face[20:80, 20:80] = 255
    
    tensor = FaceRecognizer._preprocess_face(face, (160, 160))
    assert isinstance(tensor, np.ndarray)
    assert tensor.shape == (3, 160, 160) or tensor.shape == (160, 160, 3)
    # Values should be normalized roughly to [-1, 1]
    assert tensor.min() >= -1.0
    assert tensor.max() <= 1.0

def test_extract_embedding_invalid(recognizer):
    # Empty or invalid shapes should raise ValueError or RuntimeError
    with pytest.raises((ValueError, RuntimeError)):
        recognizer.extract_embedding(np.array([]))


def test_extract_embedding_shape(recognizer):
    # Dummy face crop
    face = np.random.randint(0, 255, (120, 120, 3), dtype=np.uint8)
    embedding = recognizer.extract_embedding(face)
    
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (512,)
    
    # Should be L2 normalized (norm ≈ 1.0)
    norm = np.linalg.norm(embedding)
    assert np.isclose(norm, 1.0, atol=1e-5)

def test_compare():
    # Identical vectors should have similarity ~1.0
    v1 = np.random.randn(512).astype(np.float32)
    v1 = v1 / np.linalg.norm(v1)
    
    sim = FaceRecognizer.compare(v1, v1)
    assert np.isclose(sim, 1.0, atol=1e-5)
    
    # Orthogonal vectors should have similarity ~0.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 1.0
    v3 = np.zeros(512, dtype=np.float32)
    v3[1] = 1.0
    
    sim2 = FaceRecognizer.compare(v2, v3)
    assert np.isclose(sim2, 0.0, atol=1e-5)
