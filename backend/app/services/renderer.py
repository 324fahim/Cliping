"""Render a single clip: cut, reframe, burn captions, encode."""

from pathlib import Path

from app.services.captions import build_srt, write_ass
from app.services.reframe import plan_crop
from app.services.video_service import create_thumbnail, run_ffmpeg


def render_clip(
    source: Path,
    metadata: dict,
    start: float,
    end: float,
    words: list[dict],
    output_dir: Path,
    clip_id: str,
    aspect_ratio: str = "9:16",
    captions: bool = True,
    caption_style: str = "bold",
    face_tracking: bool = True,
) -> dict:
    """Render a clip into ``output_dir``. Returns file names + render info."""
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = end - start

    plan = plan_crop(
        source, metadata["width"], metadata["height"], start, end, aspect_ratio, face_tracking
    )

    filters = []
    if plan.needs_crop:
        filters.append(f"crop=w={plan.crop_w}:h={plan.crop_h}:x='{plan.x_expr}':y='{plan.y_expr}'")
    filters.append(f"scale={plan.out_w}:{plan.out_h}:flags=lanczos")
    filters.append("setsar=1")
    filters.append("fps=fps=30")

    ass_name = f"{clip_id}.ass"
    has_captions = captions and bool(words)
    if has_captions:
        write_ass(
            output_dir / ass_name,
            words=words, clip_start=start, clip_end=end,
            width=plan.out_w, height=plan.out_h, style_name=caption_style,
        )
        # Relative path + cwd=output_dir avoids Windows drive-letter escaping issues.
        filters.append(f"ass={ass_name}")

    graph_name = f"{clip_id}.filter.txt"
    (output_dir / graph_name).write_text(f"[0:v]{','.join(filters)}[v]", encoding="utf-8")

    video_name = f"{clip_id}.mp4"
    args = [
        "-ss", f"{start:.3f}",
        "-i", str(source.resolve()),
        "-t", f"{duration:.3f}",
        "-/filter_complex", graph_name,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
        "-af", "afade=t=in:d=0.05",
        "-movflags", "+faststart",
        video_name,
    ]
    run_ffmpeg(args, cwd=output_dir)

    thumb_name = f"{clip_id}.jpg"
    create_thumbnail(output_dir / video_name, output_dir / thumb_name, at_seconds=min(1.0, duration / 2))

    srt_name = None
    if words:
        srt_name = f"{clip_id}.srt"
        (output_dir / srt_name).write_text(build_srt(words, start, end), encoding="utf-8")

    # Keep the directory tidy (the .ass file is kept only for debugging captions).
    (output_dir / graph_name).unlink(missing_ok=True)

    return {
        "filename": video_name,
        "thumbnail": thumb_name,
        "srt": srt_name,
        "width": plan.out_w,
        "height": plan.out_h,
        "face_tracked": plan.tracked,
    }
