"""FFmpeg / FFprobe helpers."""

import json
import subprocess
from pathlib import Path

import numpy as np

# Hide console windows spawned by ffmpeg on Windows.
_CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_ffmpeg(args: list[str], cwd: Path | None = None, timeout: int | None = None) -> None:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args]
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=_CREATION_FLAGS,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed: {result.stderr.strip()[-1500:]}")


def extract_video_metadata(file_path: Path) -> dict:
    """Extract basic video information using FFprobe."""

    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries",
        "format=duration,format_name:stream=codec_type,codec_name,width,height,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json",
        str(file_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
        creationflags=_CREATION_FLAGS,
    )

    data = json.loads(result.stdout)
    streams = data.get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError("No video stream found.")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    frame_rate = video_stream.get("r_frame_rate", "0/1")
    numerator, denominator = map(int, frame_rate.split("/"))
    fps = round(numerator / denominator, 2) if denominator else 0

    width = video_stream.get("width")
    height = video_stream.get("height")

    # Phone videos are often stored rotated; report display dimensions.
    rotation = 0
    try:
        rotation = int(video_stream.get("tags", {}).get("rotate", 0))
    except (TypeError, ValueError):
        pass
    for side_data in video_stream.get("side_data_list", []) or []:
        if "rotation" in side_data:
            rotation = int(side_data["rotation"])
    if abs(rotation) % 180 == 90:
        width, height = height, width

    return {
        "duration_seconds": round(float(data.get("format", {}).get("duration", 0) or 0), 2),
        "format": data.get("format", {}).get("format_name"),
        "width": width,
        "height": height,
        "frame_rate": fps,
        "video_codec": video_stream.get("codec_name"),
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "has_audio": audio_stream is not None,
    }


def extract_audio(video_path: Path, output_path: Path) -> Path:
    """Extract 16 kHz mono WAV audio (what Whisper expects)."""
    run_ffmpeg(["-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output_path)])
    return output_path


def extract_audio_chunks(
    video_path: Path, output_dir: Path, chunk_seconds: int = 1800
) -> list[tuple[Path, float]]:
    """Extract 16 kHz mono WAV in chunks so 30+ hour videos stay under WAV limits and low RAM.

    Returns a list of ``(chunk_path, start_offset_seconds)`` with exact sample-counted offsets.
    """
    import wave

    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(output_dir / "chunk_%04d.wav")
    run_ffmpeg([
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1",
        pattern,
    ])

    chunk_files = sorted(output_dir.glob("chunk_*.wav"))
    chunks: list[tuple[Path, float]] = []
    offset = 0.0
    for chunk_path in chunk_files:
        with wave.open(str(chunk_path), "rb") as wav:
            dur = wav.getnframes() / float(wav.getframerate() or 16000)
        if dur > 0:
            chunks.append((chunk_path, offset))
            offset += dur
    return chunks


def _chunk_rms_per_second(wav_path: Path) -> np.ndarray:
    import wave

    with wave.open(str(wav_path), "rb") as wav:
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)

    seconds = int(np.ceil(samples.size / sample_rate))
    padded = np.zeros(seconds * sample_rate, dtype=np.float32)
    padded[: samples.size] = samples
    return np.sqrt(np.mean(padded.reshape(seconds, sample_rate) ** 2, axis=1))


def audio_energy_per_second(wav_path: Path) -> np.ndarray:
    """Return RMS loudness (0..1, normalised) for each second of a 16 kHz mono WAV."""
    rms = _chunk_rms_per_second(wav_path)
    if rms.size == 0:
        return np.zeros(1, dtype=np.float32)
    peak = float(np.percentile(rms, 98)) or 1.0
    return np.clip(rms / peak, 0, 1)


def audio_energy_for_chunks(chunks: list[tuple[Path, float]]) -> np.ndarray:
    """Compute per-second normalised RMS loudness across chunked WAV files using minimal RAM."""
    parts = [_chunk_rms_per_second(path) for path, _ in chunks]
    parts = [p for p in parts if p.size > 0]
    if not parts:
        return np.zeros(1, dtype=np.float32)
    rms = np.concatenate(parts)
    peak = float(np.percentile(rms, 98)) or 1.0
    return np.clip(rms / peak, 0, 1)


def create_thumbnail(video_path: Path, output_path: Path, at_seconds: float = 1.0) -> Path:
    run_ffmpeg([
        "-ss", f"{max(at_seconds, 0):.2f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", "scale=480:-2",
        "-q:v", "4",
        str(output_path),
    ])
    return output_path
