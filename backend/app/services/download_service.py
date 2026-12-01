"""Download videos from YouTube and other sites supported by yt-dlp."""

from pathlib import Path
from typing import Callable

from app.core.config import MAX_FILE_SIZE, MAX_VIDEO_DURATION


class DownloadError(Exception):
    pass


def download_video(
    url: str,
    output_dir: Path,
    video_id: str,
    on_progress: Callable[[float], None] | None = None,
) -> tuple[Path, str]:
    """Download ``url`` into ``output_dir``. Returns (file path, title)."""
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover
        raise DownloadError("yt-dlp is not installed. Run: pip install yt-dlp") from exc

    def hook(status: dict) -> None:
        if on_progress and status.get("status") == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            if total:
                on_progress(min(status.get("downloaded_bytes", 0) / total, 1.0))

    def match_filter(info: dict, *, incomplete: bool) -> str | None:
        duration = info.get("duration")
        if MAX_VIDEO_DURATION and duration and duration > MAX_VIDEO_DURATION:
            return f"Video is longer than {MAX_VIDEO_DURATION // 3600} hours."
        if info.get("is_live"):
            return "Live streams are not supported."
        return None

    options = {
        # Prefer a single MP4 up to 1080p; merge best video+audio otherwise.
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*[height<=1080]+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(output_dir / f"{video_id}.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "match_filter": match_filter,
        "progress_hooks": [hook],
    }
    if MAX_FILE_SIZE:
        options["max_filesize"] = MAX_FILE_SIZE

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:  # yt-dlp raises many exception types
        message = str(exc).replace("ERROR: ", "").strip()
        raise DownloadError(message or "Could not download this video.") from exc

    if info is None:
        raise DownloadError("This video was skipped (too long, live, or unavailable).")

    candidates = sorted(output_dir.glob(f"{video_id}.*"), key=lambda p: p.stat().st_size, reverse=True)
    candidates = [p for p in candidates if p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}]
    if not candidates:
        raise DownloadError("Download finished but no video file was produced.")

    return candidates[0], (info.get("title") or "Imported video")[:200]
