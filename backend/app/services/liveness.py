
import random

def face_liveness_score(frames) -> float:
    # TODO: Implement blink/EAR + CNN spoof detector
    return random.uniform(0.65, 0.95)

def voice_spoof_risk(wav_bytes: bytes) -> float:
    # TODO: Implement mel-CNN spoof classifier
    return random.uniform(0.05, 0.35)
