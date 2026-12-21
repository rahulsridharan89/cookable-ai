"""Application configuration and provider selection."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

MODEL_NAME = "gemini-3.8-flash"
OPENROUTER_MODEL = "openai/gpt-oss-120b"
OPENROUTER_IMAGE_MODEL = "openai/gpt-image-2.6-flare"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_PROVIDER = "openrouter"
APP_TITLE = "Cookable"
USE_AGENT = True
MAX_MISSING_INGREDIENTS = 2
RECIPES_PER_REQUEST = 3

# RAG configuration
PINECONE_INDEX = "cookable-recipes"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384
METRIC = "cosine"
BM25_K = 10
VECTOR_K = 10
FINAL_TOP_K_FORM = 5
FINAL_TOP_K_CHAT = 4
HYBRID_WEIGHTS = (0.5, 0.5)
MIN_SCORE = 0.45  # Provisional minimum cosine similarity; tune with evaluation data.


def get_llm_provider() -> str:
    """Resolve the active LLM provider from the project .env file."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    return os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()


def get_llm_model(provider: str | None = None) -> str:
    """Resolve the configured model for the selected provider."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    selected_provider = (provider or get_llm_provider()).strip().lower()
    if selected_provider == "openrouter":
        return os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL).strip() or OPENROUTER_MODEL
    if selected_provider == "gemini":
        return MODEL_NAME
    raise ValueError(f"Unsupported LLM_PROVIDER: {selected_provider}")


def get_llm_api_key(provider: str | None = None) -> str:
    """Read the API key for the selected provider without exposing it."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    selected_provider = (provider or get_llm_provider()).strip().lower()
    key_name = "OPENROUTER_API_KEY" if selected_provider == "openrouter" else "GEMINI_API_KEY"
    return os.getenv(key_name, "").strip()


def get_openrouter_image_model() -> str:
    """Resolve the image model while allowing a local .env override."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    return os.getenv("OPENROUTER_IMAGE_MODEL", OPENROUTER_IMAGE_MODEL).strip() or OPENROUTER_IMAGE_MODEL

RAG_SETTINGS = {
    "PINECONE_INDEX": PINECONE_INDEX,
    "PINECONE_CLOUD": PINECONE_CLOUD,
    "PINECONE_REGION": PINECONE_REGION,
    "EMBED_MODEL": EMBED_MODEL,
    "EMBED_DIM": EMBED_DIM,
    "METRIC": METRIC,
    "BM25_K": BM25_K,
    "VECTOR_K": VECTOR_K,
    "FINAL_TOP_K_FORM": FINAL_TOP_K_FORM,
    "FINAL_TOP_K_CHAT": FINAL_TOP_K_CHAT,
    "HYBRID_WEIGHTS": HYBRID_WEIGHTS,
    "MIN_SCORE": MIN_SCORE,
}
