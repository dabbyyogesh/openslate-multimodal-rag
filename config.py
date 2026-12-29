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

# Load .env from project root (local development only)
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


def is_cloud_deployment() -> bool:
    """Detect whether app is running on a public cloud host like Streamlit Cloud."""
    if os.getenv("STREAMLIT_SHARING_MODE"):
        return True
    if os.getenv("BYOK_ONLY", "").lower() in ("1", "true", "yes"):
        return True
    # Streamlit Community Cloud mounts apps under /mount/src/
    if str(BASE_DIR).startswith("/mount/src/"):
        return True
    return False


def default_pdf_parser_mode() -> str:
    """Use lightweight Gemini Vision mode on low-RAM cloud hosts by default."""
    return "gemini_vision" if is_cloud_deployment() else "hi_res"


def get_env_google_api_key() -> str | None:
    """Return local .env API key for CLI scripts / optional local fallback.

    NOTE: Never reads Streamlit Cloud secrets so public deployments strictly
    require every visitor to supply their own API key (BYOK).
    """
    load_dotenv(BASE_DIR / ".env", override=False)
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None


def get_google_api_key() -> str | None:
    """Return active API key: strictly per-session BYOK key in Streamlit UI."""
    try:
        import streamlit as st

        session_key = (st.session_state.get("user_google_api_key") or "").strip()
        if session_key:
            return session_key
        # Inside Streamlit sessions, do NOT auto-share the server's key publicly
        return None
    except Exception:
        return get_env_google_api_key()


def mask_api_key(api_key: str) -> str:
    """Return a safe masked preview of an API key for UI display."""
    k = api_key.strip()
    if len(k) <= 10:
        return "•" * len(k)
    return f"{k[:5]}...{k[-4:]}"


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
