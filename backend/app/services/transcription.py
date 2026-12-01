"""Speech-to-text with word timestamps using faster-whisper (runs locally)."""

import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from app.core.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL

_model = None
_model_lock = threading.Lock()


def _get_model():
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            _model = WhisperModel(
                WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE
            )
        return _model


def _load_wav_float32(audio_path: Path) -> np.ndarray:
    """Decode 16 kHz mono PCM WAV directly (avoids PyAV version issues)."""
    with wave.open(str(audio_path), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0


def transcribe(
    audio_path: Path,
    duration: float,
    language: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> dict:
    """Transcribe a single WAV file. Returns {language, segments:[{start,end,text,words:[...]}]}"""
    return transcribe_chunks(
        [(audio_path, 0.0)],
        duration=duration,
        language=language,
        on_progress=(lambda frac, _idx, _total: on_progress(frac)) if on_progress else None,
    )


def transcribe_chunks(
    chunks: list[tuple[Path, float]],
    duration: float,
    language: str | None = None,
    on_progress: Callable[[float, int, int], None] | None = None,
    cleanup_chunks: bool = False,
) -> dict:
    """Transcribe a sequence of WAV chunks with exact time offsets (constant RAM for 30+ hr videos)."""
    model = _get_model()
    detected_language = language or None
    segments: list[dict] = []
    total_chunks = len(chunks)

    for idx, (chunk_path, offset) in enumerate(chunks, start=1):
        audio = _load_wav_float32(chunk_path)
        if audio.size > 0:
            segments_iter, info = model.transcribe(
                audio,
                language=detected_language,
                word_timestamps=True,
                vad_filter=True,
                beam_size=5,
            )
            if detected_language is None and getattr(info, "language", None):
                detected_language = info.language

            for segment in segments_iter:
                words = [
                    {
                        "start": round(offset + w.start, 3),
                        "end": round(offset + w.end, 3),
                        "word": w.word.strip(),
                    }
                    for w in (segment.words or [])
                    if w.word.strip()
                ]
                segments.append({
                    "start": round(offset + segment.start, 3),
                    "end": round(offset + segment.end, 3),
                    "text": segment.text.strip(),
                    "words": words,
                })
                if on_progress and duration:
                    on_progress(min((offset + segment.end) / duration, 1.0), idx, total_chunks)

        if cleanup_chunks:
            chunk_path.unlink(missing_ok=True)
        if on_progress and duration:
            on_progress(min(idx / max(total_chunks, 1), 1.0), idx, total_chunks)

    return {"language": detected_language, "segments": segments}


def words_in_range(transcript: dict, start: float, end: float) -> list[dict]:
    return [
        word
        for segment in transcript.get("segments", [])
        if segment["end"] >= start and segment["start"] <= end
        for word in segment.get("words", [])
        if word["start"] >= start - 0.05 and word["end"] <= end + 0.05
    ]


def text_in_range(transcript: dict, start: float, end: float) -> str:
    return " ".join(w["word"] for w in words_in_range(transcript, start, end)).strip()
