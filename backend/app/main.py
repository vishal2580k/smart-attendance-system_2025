
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import auth, enroll, verify

app = FastAPI(title="Smart Attendance MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/auth", tags=["auth"])
app.include_router(enroll.router, prefix="/enroll", tags=["enroll"])
app.include_router(verify.router, prefix="/verify", tags=["verify"])

@app.get("/health")
def health():
    return {"status": "ok"}
