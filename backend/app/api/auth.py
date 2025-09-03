
from fastapi import APIRouter
router = APIRouter()

# MVP: no real auth; just a stub endpoint to show where JWT would be issued.
@router.post("/login")
def login():
    return {"token": "demo-token"}
