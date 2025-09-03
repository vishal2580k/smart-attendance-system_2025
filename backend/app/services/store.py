
from pathlib import Path
import os, json, base64, uuid
import numpy as np
from ..core.config import settings

DATA_DIR = Path(settings.data_dir)
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "embeddings.json"

def _load_db():
    if DB_PATH.exists():
        return json.loads(DB_PATH.read_text())
    return {}

def _save_db(obj):
    DB_PATH.write_text(json.dumps(obj))

def store_embedding(user_id: str, face_vec=None, voice_vec=None):
    db = _load_db()
    rec = db.get(user_id, {})
    if face_vec is not None:
        rec["face"] = face_vec.tolist()
    if voice_vec is not None:
        rec["voice"] = voice_vec.tolist()
    db[user_id] = rec
    _save_db(db)

def get_embedding(user_id: str):
    db = _load_db()
    rec = db.get(user_id, {})
    out = {}
    if "face" in rec:
        out["face"] = np.array(rec["face"], dtype=float)
    if "voice" in rec:
        out["voice"] = np.array(rec["voice"], dtype=float)
    return out

def store_asset(user_id: str, kind: str, content: bytes, suffix=".bin"):
    uid = str(uuid.uuid4())
    user_dir = DATA_DIR / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    path = user_dir / f"{uid}{suffix}"
    with open(path, "wb") as f:
        f.write(content)
    return uid
