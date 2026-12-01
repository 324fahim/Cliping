"""Application settings, loaded from environment variables / backend/.env."""

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

STORAGE_DIR = Path(os.getenv("CLIPFORGE_STORAGE_DIR", BACKEND_DIR / "storage"))
UPLOAD_DIR = STORAGE_DIR / "uploads"
CLIPS_DIR = STORAGE_DIR / "clips"
WORK_DIR = STORAGE_DIR / "work"
DB_PATH = STORAGE_DIR / "clipforge.db"

for _directory in (UPLOAD_DIR, CLIPS_DIR, WORK_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
# Default 50 GB / 36 hours (set to 0 for unlimited)
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "51200")) * 1024 * 1024
MAX_VIDEO_DURATION = int(os.getenv("MAX_VIDEO_DURATION_SECONDS", str(36 * 60 * 60)))
AUDIO_CHUNK_SECONDS = int(os.getenv("AUDIO_CHUNK_SECONDS", "1800"))  # 30-min chunks

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if origin.strip()
]

# Transcription (faster-whisper)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# Highlight detection (optional LLMs). If neither key is set, a built-in
# heuristic scorer is used instead.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

MAX_WORKERS = int(os.getenv("MAX_WORKERS", "1"))
