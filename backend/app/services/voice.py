
import numpy as np
from numpy.linalg import norm

def voice_embed(wav_bytes: bytes) -> np.ndarray:
    # TODO: Replace with ECAPA-TDNN embedding
    seed = sum(wav_bytes[:1024]) if wav_bytes else 7
    rng = np.random.default_rng(seed)
    v = rng.normal(size=256).astype(np.float32)
    v /= (norm(v) + 1e-9)
    return v

def similarity(a: np.ndarray, b: np.ndarray | None) -> float:
    if b is None:
        return 0.0
    a = a / (norm(a) + 1e-9)
    b = b / (norm(b) + 1e-9)
    return float(a @ b)
