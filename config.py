"""Configuration and environment helpers for OpenSlate Multimodal RAG."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "openslate.db"

# Ensure Windows Poppler / Tesseract default locations are on PATH if present
WINDOWS_EXTRA_PATHS = [
    r"C:\Program Files\Tesseract-OCR",
    r"C:\poppler\Library\bin",
]

for _p in WINDOWS_EXTRA_PATHS:
    if os.path.isdir(_p) and _p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")

# Ensure runtime directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from project root
load_dotenv(BASE_DIR / ".env")

# Default Gemini free-tier models (matching multi_modal_rag.ipynb)
DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
DEFAULT_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# Default chunking & retrieval settings (matching multi_modal_rag.ipynb)
DEFAULT_MAX_CHARS = 3000
DEFAULT_NEW_AFTER_N_CHARS = 2400
DEFAULT_COMBINE_UNDER_N_CHARS = 500
DEFAULT_TOP_K = 5
MAX_UPLOAD_MB = 50


def get_google_api_key() -> str | None:
    """Return configured Google/Gemini API key from environment, .env, or Streamlit secrets."""
    load_dotenv(BASE_DIR / ".env", override=False)
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY") or None
    except Exception:
        return None


def get_project_chroma_dir(project_id: str) -> Path:
    """Return persistent ChromaDB directory for a project."""
    path = CHROMA_DIR / f"project_{project_id}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_project_upload_dir(project_id: str) -> Path:
    """Return local upload storage directory for a project."""
    path = UPLOADS_DIR / project_id
    path.mkdir(parents=True, exist_ok=True)
    return path
