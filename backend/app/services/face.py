
import numpy as np
from numpy.linalg import norm

def face_embed(image_bytes: bytes) -> np.ndarray:
    # TODO: Replace with actual model inference (InsightFace)
    # For MVP, return a deterministic pseudo-embedding using hash
    seed = sum(image_bytes[:1024]) if image_bytes else 42
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype(np.float32)
    v /= (norm(v) + 1e-9)
    return v

def similarity(a: np.ndarray, b: np.ndarray | None) -> float:
    if b is None:
        return 0.0
    a = a / (norm(a) + 1e-9)
    b = b / (norm(b) + 1e-9)
    return float(a @ b)
