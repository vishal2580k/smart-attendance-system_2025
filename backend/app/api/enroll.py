
from fastapi import APIRouter, UploadFile, File, Form
from typing import Dict, Any
import numpy as np
from ..services import face as face_svc, voice as voice_svc
from ..services.store import store_embedding, store_asset

router = APIRouter()

@router.post("/face")
async def enroll_face(user_id: str = Form("demo"), image: UploadFile = File(...)):
    img = await image.read()
    emb = face_svc.face_embed(img)
    store_embedding(user_id, face_vec=emb)
    asset_id = store_asset(user_id, kind="face_image", content=img, suffix=".jpg")
    return {"ok": True, "user_id": user_id, "asset_id": asset_id, "face_dim": int(emb.shape[0])}

@router.post("/voice")
async def enroll_voice(user_id: str = Form("demo"), audio: UploadFile = File(...)):
    wav = await audio.read()
    emb = voice_svc.voice_embed(wav)
    store_embedding(user_id, voice_vec=emb)
    asset_id = store_asset(user_id, kind="voice_audio", content=wav, suffix=".webm")
    return {"ok": True, "user_id": user_id, "asset_id": asset_id, "voice_dim": int(emb.shape[0])}
