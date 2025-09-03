
from fastapi import APIRouter, UploadFile, File, Form
from typing import Optional
from ..services import face as face_svc, voice as voice_svc, liveness as live_svc, fusion as fuse
from ..services.store import get_embedding, store_asset

router = APIRouter()

@router.post("/face")
async def verify_face(user_id: str = Form("demo"), image: UploadFile = File(...)):
    img = await image.read()
    face_vec = face_svc.face_embed(img)
    ref = get_embedding(user_id)
    S_face = face_svc.similarity(face_vec, ref.get("face"))
    L_face = live_svc.face_liveness_score(None)
    R_face = 1.0 - L_face
    decision = (S_face >= 0.55) and (L_face >= 0.6) and (R_face <= 0.4)
    store_asset(user_id, "evidence_frame", img, suffix=".jpg")
    return {"score": S_face, "liveness_score": L_face, "spoof_risk": R_face, "decision": decision}

@router.post("/voice")
async def verify_voice(user_id: str = Form("demo"), audio: UploadFile = File(...)):
    wav = await audio.read()
    voice_vec = voice_svc.voice_embed(wav)
    ref = get_embedding(user_id)
    S_voice = voice_svc.similarity(voice_vec, ref.get("voice"))
    R_voice = live_svc.voice_spoof_risk(wav)
    decision = (S_voice >= 0.55) and (R_voice <= 0.4)
    store_asset(user_id, "evidence_frame", wav, suffix=".webm")
    return {"score": S_voice, "spoof_risk": R_voice, "decision": decision}

@router.post("/fusion")
async def verify_fusion(
    user_id: str = Form("demo"),
    mode: str = Form("OR"),
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
):
    S_face=L_face=R_face=S_voice=R_voice=None

    if image is not None:
        img = await image.read()
        q = face_svc.face_embed(img)
        ref = get_embedding(user_id)
        S_face = face_svc.similarity(q, ref.get("face"))
        L_face = live_svc.face_liveness_score(None)
        R_face = 1.0 - L_face
        store_asset(user_id, "evidence_frame", img, suffix=".jpg")

    if audio is not None:
        wav = await audio.read()
        qv = voice_svc.voice_embed(wav)
        ref = get_embedding(user_id)
        S_voice = voice_svc.similarity(qv, ref.get("voice"))
        R_voice = live_svc.voice_spoof_risk(wav)
        store_asset(user_id, "evidence_frame", wav, suffix=".webm")

    if mode.upper() == "OR":
        decision = fuse.or_decision(S_face or 0, L_face or 0, R_face or 1, S_voice or 0, R_voice or 1)
        fused = None
    else:
        fused = fuse.fused_score(S_face or 0, L_face or 0, R_face or 1, S_voice or 0, R_voice or 1)
        decision = fused >= fuse.DEFAULTS["T_fusion"]

    return {
        "S_face": S_face, "L_face": L_face, "R_face": R_face,
        "S_voice": S_voice, "R_voice": R_voice,
        "mode": mode.upper(), "fused": fused, "decision": decision
    }
