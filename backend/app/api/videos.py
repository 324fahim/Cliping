import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.core.config import ALLOWED_EXTENSIONS, CLIPS_DIR, MAX_FILE_SIZE, UPLOAD_DIR
from app.models import database as db
from app.models.schemas import ImportRequest, ProcessOptions
from app.services.video_service import extract_video_metadata
from app.workers import pipeline

router = APIRouter(prefix="/api", tags=["Videos"])

ACTIVE_STATUSES = {"queued", "downloading", "processing"}


def _serialize_clip(clip: dict) -> dict:
    base = f"/media/clips/{clip['video_id']}"
    return {
        **clip,
        "duration": round(clip["end"] - clip["start"], 2),
        "video_url": f"{base}/{clip['filename']}" if clip.get("filename") else None,
        "thumbnail_url": f"{base}/{clip['thumbnail']}" if clip.get("thumbnail") else None,
        "srt_url": f"{base}/{clip['id']}.srt"
        if clip.get("filename") and (CLIPS_DIR / clip["video_id"] / f"{clip['id']}.srt").exists()
        else None,
        "download_url": f"/api/clips/{clip['id']}/download" if clip.get("filename") else None,
    }


def _serialize_video(video: dict, include_clips: bool = True) -> dict:
    data = {
        **video,
        "source_video_url": f"/media/uploads/{video['filename']}" if video.get("filename") else None,
    }
    if video.get("cover"):
        data["cover_url"] = f"/media/clips/{video['id']}/{video['cover']}"
    if include_clips:
        data["clips"] = [_serialize_clip(c) for c in db.list_clips(video["id"])]
    return data


def _parse_options(raw: str | None) -> ProcessOptions:
    if not raw:
        return ProcessOptions()
    try:
        return ProcessOptions.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid options: {exc}") from exc


def _get_or_404(video_id: str) -> dict:
    video = db.get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    return video


@router.post("/videos/upload", status_code=201)
async def upload_video(
    file: UploadFile = File(...),
    options: str | None = Form(default=None, description="JSON-encoded ProcessOptions"),
    auto_process: bool = Form(default=True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    extension = Path(file.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Use MP4, MOV, MKV, or WEBM.",
        )

    process_options = _parse_options(options)

    video_id = str(uuid4())
    saved_filename = f"{video_id}{extension}"
    file_path = UPLOAD_DIR / saved_filename
    total_size = 0

    try:
        with file_path.open("wb") as destination:
            while chunk := await file.read(4 * 1024 * 1024):
                total_size += len(chunk)
                if MAX_FILE_SIZE and total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video is too large. Maximum size is {MAX_FILE_SIZE // (1024 * 1024)} MB.",
                    )
                destination.write(chunk)
    except Exception:
        file_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total_size == 0:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    try:
        metadata = extract_video_metadata(file_path)
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, KeyError, ZeroDivisionError):
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="This file couldn't be read as a video. Is it corrupted?",
        )

    title = re.sub(r"[_\-]+", " ", Path(file.filename).stem).strip()[:200] or "Untitled video"
    video = db.create_video(
        id=video_id,
        title=title,
        source_type="upload",
        filename=saved_filename,
        size_bytes=total_size,
        metadata=metadata,
        status="uploaded",
        stage="Uploaded",
        options=process_options.model_dump(),
    )

    if auto_process:
        pipeline.submit(video_id)
        video = db.get_video(video_id)

    return _serialize_video(video)  # type: ignore[arg-type]


@router.post("/videos/import", status_code=201)
def import_video(payload: ImportRequest):
    url = str(payload.url)
    video_id = str(uuid4())
    db.create_video(
        id=video_id,
        title=url[:200],
        source_type="url",
        source_url=url,
        status="queued",
        stage="Queued",
        options=payload.options.model_dump(),
    )
    pipeline.submit(video_id)
    return _serialize_video(db.get_video(video_id))  # type: ignore[arg-type]


@router.get("/videos")
def list_videos():
    return [_serialize_video(v, include_clips=False) for v in db.list_videos()]


@router.get("/videos/{video_id}")
def get_video(video_id: str):
    return _serialize_video(_get_or_404(video_id))


@router.get("/videos/{video_id}/transcript")
def get_transcript(video_id: str):
    video = db.get_video(video_id, include_transcript=True)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    return video.get("transcript") or {"language": None, "segments": []}


@router.post("/videos/{video_id}/process")
def process_video(video_id: str, options: ProcessOptions | None = None):
    video = _get_or_404(video_id)
    if video["status"] in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="This video is already being processed.")
    if video["source_type"] == "upload" and not video.get("filename"):
        raise HTTPException(status_code=400, detail="The source video is missing.")
    if options is not None:
        db.update_video(video_id, options=options.model_dump())
    pipeline.submit(video_id)
    return _serialize_video(_get_or_404(video_id))


@router.delete("/videos/{video_id}", status_code=204)
def delete_video(video_id: str):
    video = _get_or_404(video_id)
    if video["status"] in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="Wait for processing to finish before deleting.")
    pipeline.delete_video_files(video)
    db.delete_video(video_id)


@router.get("/clips/{clip_id}/download")
def download_clip(clip_id: str):
    clip = db.get_clip(clip_id)
    if clip is None or not clip.get("filename"):
        raise HTTPException(status_code=404, detail="Clip not found.")
    path = CLIPS_DIR / clip["video_id"] / clip["filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip file is missing.")
    safe_title = re.sub(r"[^\w\- ]+", "", clip["title"]).strip().replace(" ", "_")[:60] or "clip"
    return FileResponse(path, media_type="video/mp4", filename=f"{safe_title}.mp4")
