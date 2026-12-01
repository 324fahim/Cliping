import importlib.util
import shutil

from fastapi import APIRouter

from app.core.config import WHISPER_MODEL
from app.services.highlights import llm_provider

router = APIRouter(prefix="/api/system", tags=["System"])


@router.get("/status")
def system_status():
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "transcription": importlib.util.find_spec("faster_whisper") is not None,
        "whisper_model": WHISPER_MODEL,
        "url_import": importlib.util.find_spec("yt_dlp") is not None,
        "face_tracking": importlib.util.find_spec("cv2") is not None,
        "highlight_engine": llm_provider() or "heuristic",
    }
