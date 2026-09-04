"""FastAPI application entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from .config import get_settings
from .database import engine, Base, check_connection
from .routers import auth, patient, caretaker, matching, llm
from .llm.client import OllamaClient

settings = get_settings()

# Create DB tables
Base.metadata.create_all(bind=engine)

# Ensure upload dir exists
os.makedirs(settings.upload_dir, exist_ok=True)

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Alzheimer's prediction and caretaker matching system",
)
# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files (Grad-CAM overlay images etc.)
app.mount("/uploads", StaticFiles(directory=settings.upload_dir), name="uploads")

# Routers
app.include_router(auth.router)
app.include_router(patient.router)
app.include_router(caretaker.router)
app.include_router(matching.router)
app.include_router(llm.router)


@app.on_event("startup")
async def check_llm_on_startup():
    """
    On startup, check if Ollama is running and log its status.
    Does NOT block startup if Ollama is offline — LLM features just degrade gracefully.
    """
    client = OllamaClient()
    if client.is_available():
        if client.model_is_pulled():
            print(f"✓ Ollama running — model {client.model} ready")
        else:
            print(f"⚠ Ollama running but model not pulled yet.")
            print(f"  Run:  ollama run {client.model}")
    else:
        print("⚠ Ollama not detected — LLM features disabled.")
        print("  To enable: install Ollama from https://ollama.com")
        print(f"  Then run:  ollama run mistral:7b-instruct-q4_K_M")


@app.get("/")
def health():
    return {"status": "ok", "app": settings.app_name}


@app.get("/api/health")
def api_health():
    db_ok = check_connection()
    return {
        "status": "ok" if db_ok else "degraded",
        "database": "connected" if db_ok else "unreachable",
    }
