"""Speech-to-text with word timestamps using faster-whisper (runs locally)."""

import threading
from pathlib import Path
from typing import Callable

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


def transcribe(
    audio_path: Path,
    duration: float,
    language: str | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> dict:
    """Transcribe audio. Returns {language, segments:[{start,end,text,words:[...]}]}"""
    model = _get_model()
    # Decode the 16 kHz mono WAV ourselves (avoids PyAV version incompatibilities).
    import wave

    import numpy as np

    with wave.open(str(audio_path), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    audio = samples.astype(np.float32) / 32768.0

    segments_iter, info = model.transcribe(
        audio,
        language=language or None,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
    )

    segments = []
    for segment in segments_iter:
        words = [
            {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip()}
            for w in (segment.words or [])
            if w.word.strip()
        ]
        segments.append({
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": segment.text.strip(),
            "words": words,
        })
        if on_progress and duration:
            on_progress(min(segment.end / duration, 1.0))

    return {"language": info.language, "segments": segments}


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
