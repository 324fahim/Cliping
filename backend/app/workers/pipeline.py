"""Background job pipeline: download → transcribe → find highlights → render clips."""

import logging
import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from app.core.config import (
    AUDIO_CHUNK_SECONDS,
    CLIPS_DIR,
    MAX_VIDEO_DURATION,
    MAX_WORKERS,
    UPLOAD_DIR,
    WORK_DIR,
)
from app.models import database as db
from app.services.download_service import download_video
from app.services.highlights import find_highlights
from app.services.renderer import render_clip
from app.services.transcription import text_in_range, transcribe_chunks, words_in_range
from app.services.video_service import (
    audio_energy_for_chunks,
    extract_audio_chunks,
    extract_video_metadata,
)

log = logging.getLogger("clipforge.pipeline")

_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="clipforge-job")


class Progress:
    """Maps stage-local progress (0..1) into the overall 0..100 bar."""

    def __init__(self, video_id: str):
        self.video_id = video_id
        self._last = -1.0
        self._last_stage = ""

    def set(self, stage: str, start: float, end: float, fraction: float = 0.0, status: str = "processing") -> None:
        value = round(start + (end - start) * max(0.0, min(fraction, 1.0)), 1)
        if abs(value - self._last) >= 0.5 or stage != self._last_stage or fraction in (0.0, 1.0):
            self._last = value
            self._last_stage = stage
            db.update_video(self.video_id, stage=stage, progress=value, status=status)


def submit(video_id: str) -> None:
    db.update_video(video_id, status="queued", stage="Queued", progress=0, error=None)
    _executor.submit(_run_safe, video_id)


def _run_safe(video_id: str) -> None:
    try:
        _run(video_id)
    except Exception as exc:
        log.error("Job %s failed:\n%s", video_id, traceback.format_exc())
        db.update_video(video_id, status="failed", error=str(exc)[:1000] or exc.__class__.__name__)
    finally:
        shutil.rmtree(WORK_DIR / video_id, ignore_errors=True)


def _run(video_id: str) -> None:
    video = db.get_video(video_id, include_transcript=True)
    if video is None:
        return
    options = video.get("options") or {}
    progress = Progress(video_id)
    work_dir = WORK_DIR / video_id
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download (URL imports only)
    if video["source_type"] == "url" and not video.get("filename"):
        progress.set("Downloading video", 0, 15, status="downloading")
        path, title = download_video(
            video["source_url"], UPLOAD_DIR, video_id,
            on_progress=lambda f: progress.set("Downloading video", 0, 15, f, status="downloading"),
        )
        db.update_video(video_id, filename=path.name, title=title, size_bytes=path.stat().st_size)
        video = db.get_video(video_id, include_transcript=True)
        assert video is not None

    source = UPLOAD_DIR / video["filename"]
    if not source.exists():
        raise FileNotFoundError("The source video file is missing.")

    # 2. Inspect
    progress.set("Analyzing video", 15, 17)
    metadata = extract_video_metadata(source)
    db.update_video(video_id, metadata=metadata)
    duration = metadata["duration_seconds"]
    if MAX_VIDEO_DURATION and duration > MAX_VIDEO_DURATION:
        raise ValueError(f"Video is longer than the {MAX_VIDEO_DURATION // 3600}-hour limit.")
    if duration < 3:
        raise ValueError("Video is too short to clip (minimum 3 seconds).")

    # 3. Transcribe (reusing cached transcript when regenerating with same language)
    cached_transcript = video.get("transcript")
    requested_lang = options.get("language") or None
    can_reuse_transcript = (
        isinstance(cached_transcript, dict)
        and bool(cached_transcript.get("segments"))
        and (requested_lang is None or cached_transcript.get("language") == requested_lang)
    )

    transcript: dict = {"language": None, "segments": []}
    energy = None
    if metadata.get("has_audio"):
        if can_reuse_transcript:
            transcript = cached_transcript  # type: ignore[assignment]
            progress.set("Using cached transcript", 54, 55, 1.0)
        else:
            progress.set("Extracting audio chunks", 17, 20)
            chunks = extract_audio_chunks(source, work_dir / "chunks", chunk_seconds=AUDIO_CHUNK_SECONDS)
            energy = audio_energy_for_chunks(chunks)

            total_chunks = len(chunks)
            initial_label = (
                f"Transcribing chunk 1 of {total_chunks}"
                if total_chunks > 1
                else "Transcribing speech (first run downloads the model)"
            )
            progress.set(initial_label, 20, 55)

            def _on_transcribe_progress(frac: float, idx: int, total: int) -> None:
                label = f"Transcribing chunk {idx} of {total}" if total > 1 else "Transcribing speech"
                progress.set(label, 20, 55, frac)

            transcript = transcribe_chunks(
                chunks,
                duration,
                language=requested_lang,
                on_progress=_on_transcribe_progress,
                cleanup_chunks=True,
            )
            db.update_video(video_id, transcript=transcript)

    # 4. Highlights
    progress.set("Finding the best moments", 55, 60)
    highlights, method = find_highlights(
        transcript, energy, duration,
        count=options.get("num_clips", 5),
        min_len=options.get("min_duration", 20),
        max_len=options.get("max_duration", 60),
    )
    if not highlights:
        raise ValueError("Couldn't find any usable moments in this video.")
    db.update_video(video_id, highlight_method=method)

    # Replace any previous clips (re-processing).
    db.delete_clips(video_id)
    clip_dir = CLIPS_DIR / video_id
    shutil.rmtree(clip_dir, ignore_errors=True)

    clip_ids = []
    for index, h in enumerate(highlights):
        clip_id = uuid4().hex[:12]
        clip_ids.append(clip_id)
        db.create_clip(
            id=clip_id, video_id=video_id, idx=index, title=h.title, reason=h.reason,
            hook=h.hook, score=h.score, start=h.start, end=h.end,
            transcript=text_in_range(transcript, h.start, h.end), status="pending",
        )

    # 5. Render
    failures = 0
    for index, (clip_id, h) in enumerate(zip(clip_ids, highlights)):
        span = 40 / len(highlights)
        progress.set(f"Rendering clip {index + 1} of {len(highlights)}", 60 + span * index, 60 + span * (index + 1))
        db.update_clip(clip_id, status="rendering")
        try:
            result = render_clip(
                source, metadata, h.start, h.end,
                words=words_in_range(transcript, h.start, h.end),
                output_dir=clip_dir, clip_id=clip_id,
                aspect_ratio=options.get("aspect_ratio", "9:16"),
                captions=options.get("captions", True),
                caption_style=options.get("caption_style", "bold"),
                face_tracking=options.get("face_tracking", True),
            )
            db.update_clip(clip_id, status="ready", filename=result["filename"], thumbnail=result["thumbnail"])
        except Exception:
            failures += 1
            log.error("Rendering clip %s failed:\n%s", clip_id, traceback.format_exc())
            db.update_clip(clip_id, status="failed")

    if failures == len(highlights):
        raise RuntimeError("All clips failed to render. Check that FFmpeg is installed with libass/libx264.")

    db.update_video(video_id, status="completed", stage="Done", progress=100)


def delete_video_files(video: dict) -> None:
    if video.get("filename"):
        (UPLOAD_DIR / video["filename"]).unlink(missing_ok=True)
    shutil.rmtree(CLIPS_DIR / video["id"], ignore_errors=True)
    shutil.rmtree(WORK_DIR / video["id"], ignore_errors=True)
    for leftover in Path(UPLOAD_DIR).glob(f"{video['id']}.*"):
        leftover.unlink(missing_ok=True)
