"""Application configuration — reads from .env file."""

from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    # App
    app_name: str = "Alzheimer Prediction System"
    debug: bool = False

    # Database — Supabase transaction pooler URL (port 6543) recommended
    database_url: str = "postgresql://postgres.yourref:password@aws-0-region.pooler.supabase.com:6543/postgres"

    # Supabase project credentials (optional — for Supabase client SDK usage)
    supabase_url: str = ""
    supabase_anon_key: str = ""
    supabase_service_key: str = ""

    # JWT
    secret_key: str = "CHANGE_ME_IN_PRODUCTION_USE_LONG_RANDOM_STRING"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24  # 24 hours

    # File storage
    upload_dir: str = os.path.join(os.path.dirname(__file__), "uploads")
    max_upload_mb: int = 50

    # CORS — frontend origin
    frontend_url: str = "http://localhost:3000"

    # Local LLM — Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    class Config:
        env_file = os.path.join(os.path.dirname(__file__), ".env")


@lru_cache
def get_settings() -> Settings:
    return Settings()
