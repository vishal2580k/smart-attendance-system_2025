
from pydantic import BaseModel
from typing import Dict, Any

class Settings(BaseModel):
    secret_key: str = "dev-secret-change-me"
    data_dir: str = "data"

settings = Settings()
