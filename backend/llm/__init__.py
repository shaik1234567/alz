# LLM package — Ollama local model integration
from .client import OllamaClient
from .clinical_narrator import ClinicalNarrator

__all__ = ["OllamaClient", "ClinicalNarrator"]
