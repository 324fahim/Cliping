"""Find the most engaging moments of a video.

Strategy:
1. If GEMINI_API_KEY or OPENAI_API_KEY is configured, ask an LLM to pick
   viral-worthy segments from the timestamped transcript.
2. Otherwise (or if the LLM call fails) use a built-in heuristic that scores
   candidate windows by hook phrases, emotion, questions, speech density and
   audio energy.
Clip boundaries are always snapped to sentence/word boundaries.
"""

import json
import logging
import re
from dataclasses import dataclass, field

import httpx
import numpy as np

from app.core.config import GEMINI_API_KEY, GEMINI_MODEL, OPENAI_API_KEY, OPENAI_MODEL

log = logging.getLogger("clipforge.highlights")


@dataclass
class Highlight:
    start: float
    end: float
    title: str
    reason: str = ""
    hook: str = ""
    score: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


# --------------------------------------------------------------------------
# Heuristic scoring
# --------------------------------------------------------------------------

HOOK_PHRASES = [
    "here's the thing", "the secret", "the truth", "nobody", "no one", "never",
    "always", "the biggest", "the best", "the worst", "mistake", "you need to",
    "you have to", "i realized", "what if", "imagine", "the reason", "why",
    "how to", "stop", "listen", "crazy", "insane", "shocking", "surprising",
    "important", "game changer", "the problem", "here's how", "let me tell you",
    "story", "changed my life", "most people", "the key", "number one", "tip",
    "hack", "trick", "lesson", "learned", "actually", "honestly", "truth is",
]
EMOTION_WORDS = [
    "love", "hate", "amazing", "incredible", "terrible", "fear", "scared",
    "angry", "happy", "sad", "wow", "unbelievable", "hilarious", "funny",
    "brutal", "powerful", "beautiful", "huge", "massive", "money", "million",
    "billion", "dead", "died", "failed", "success", "win", "lost", "secret",
]
FILLER_START = re.compile(r"^(and|but|so|um+|uh+|like|yeah|okay|ok|or|because)\b", re.I)
SENTENCE_END = re.compile(r"[.!?…]['\"]?$")


def _sentences(transcript: dict) -> list[dict]:
    """Split whisper segments into sentence-level units using word timestamps."""
    sentences: list[dict] = []
    for segment in transcript.get("segments", []):
        words = segment.get("words") or []
        if not words:
            if segment.get("text"):
                sentences.append({"start": segment["start"], "end": segment["end"], "text": segment["text"]})
            continue
        current: list[dict] = []
        for word in words:
            current.append(word)
            if SENTENCE_END.search(word["word"]):
                sentences.append(_join(current))
                current = []
        if current:
            sentences.append(_join(current))
    return sentences


def _join(words: list[dict]) -> dict:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": " ".join(w["word"] for w in words).strip(),
    }


def _text_score(text: str) -> float:
    lowered = text.lower()
    score = 0.0
    score += 1.5 * sum(lowered.count(p) for p in HOOK_PHRASES)
    score += 1.0 * sum(len(re.findall(rf"\b{w}\b", lowered)) for w in EMOTION_WORDS)
    score += 1.2 * text.count("?")
    score += 0.8 * text.count("!")
    score += 0.6 * len(re.findall(r"\b\d+(\.\d+)?%?\b", text))
    score += 0.5 * len(re.findall(r"\byou\b", lowered))
    return score


def _energy(energy: np.ndarray | None, start: float, end: float) -> tuple[float, float]:
    if energy is None or energy.size == 0:
        return 0.5, 0.0
    window = energy[int(start): max(int(np.ceil(end)), int(start) + 1)]
    if window.size == 0:
        return 0.5, 0.0
    return float(window.mean()), float(window.std())


def _overlaps(a: Highlight, b: Highlight, tolerance: float = 1.0) -> bool:
    return a.start < b.end - tolerance and b.start < a.end - tolerance


def _select(candidates: list[Highlight], count: int) -> list[Highlight]:
    chosen: list[Highlight] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        if all(not _overlaps(candidate, c) for c in chosen):
            chosen.append(candidate)
        if len(chosen) >= count:
            break
    return chosen


def _make_title(text: str, max_words: int = 8) -> str:
    first = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    words = FILLER_START.sub("", first).strip(" ,").split()
    title = " ".join(words[:max_words]).strip(" ,.")
    if len(words) > max_words:
        title += "…"
    return (title[:1].upper() + title[1:]) if title else "Highlight"


def heuristic_highlights(
    transcript: dict,
    energy: np.ndarray | None,
    duration: float,
    count: int,
    min_len: float,
    max_len: float,
) -> list[Highlight]:
    sentences = _sentences(transcript)

    if not sentences:
        return _energy_only(energy, duration, count, min_len, max_len)

    # Pre-compute per-sentence metrics with prefix sums so 30+ hour videos score in O(1) per window.
    n = len(sentences)
    sent_scores = [_text_score(s["text"]) for s in sentences]
    sent_words = [len(s["text"].split()) for s in sentences]
    sent_ends = [1.0 if SENTENCE_END.search(s["text"]) else 0.0 for s in sentences]
    sent_filler = [1.5 if FILLER_START.match(s["text"]) else 0.0 for s in sentences]

    score_prefix = [0.0] * (n + 1)
    words_prefix = [0] * (n + 1)
    for k in range(n):
        score_prefix[k + 1] = score_prefix[k] + sent_scores[k]
        words_prefix[k + 1] = words_prefix[k] + sent_words[k]

    # Prefix sums for O(1) mean and std of audio energy.
    has_energy = energy is not None and energy.size > 0
    if has_energy:
        e_arr = energy.astype(np.float64)
        e_sum = np.concatenate(([0.0], np.cumsum(e_arr)))
        e_sq = np.concatenate(([0.0], np.cumsum(e_arr * e_arr)))
        e_len = e_arr.size

    target = (min_len + max_len) / 2
    candidates: list[Highlight] = []
    for i in range(n):
        first = sentences[i]
        hook_bonus = 1.5 * sent_scores[i]
        filler_penalty = sent_filler[i]
        s_idx = int(first["start"])
        for j in range(i, n):
            length = sentences[j]["end"] - first["start"]
            if length > max_len:
                break
            if length < min_len:
                continue

            words = words_prefix[j + 1] - words_prefix[i]
            window_text_score = score_prefix[j + 1] - score_prefix[i]
            if has_energy:
                a = max(0, min(s_idx, e_len))
                b = max(a + 1, min(int(np.ceil(sentences[j]["end"])), e_len))
                cnt = b - a
                if cnt > 0 and b <= e_len:
                    mean_energy = float((e_sum[b] - e_sum[a]) / cnt)
                    var = float((e_sq[b] - e_sq[a]) / cnt) - mean_energy * mean_energy
                    var_energy = float(np.sqrt(var)) if var > 0 else 0.0
                else:
                    mean_energy, var_energy = 0.5, 0.0
            else:
                mean_energy, var_energy = 0.5, 0.0

            body = window_text_score / max(length / 30, 1)           # density of interest
            density = min(words / length, 4.0) / 4.0                 # talkative > silent
            ending = sent_ends[j]
            length_fit = 1 - abs(length - target) / max(target, 1)

            score = (
                hook_bonus + body + 3 * density + 3 * mean_energy + 4 * var_energy
                + ending + length_fit - filler_penalty
            )
            candidates.append(Highlight(
                start=first["start"],
                end=sentences[j]["end"],
                title="",
                hook=first["text"][:160],
                reason="",
                score=score,
            ))

    if not candidates:  # very short video – take everything
        return [Highlight(start=sentences[0]["start"], end=min(sentences[-1]["end"], sentences[0]["start"] + max_len),
                          title=_make_title(sentences[0]["text"]), hook=sentences[0]["text"][:160], score=1.0)]

    chosen = _select(candidates, count)
    if chosen:
        best, worst = chosen[0].score, chosen[-1].score
        for c in chosen:
            normalised = 0.6 + 0.39 * ((c.score - worst) / (best - worst) if best != worst else 1)
            c.score = round(normalised * 100)
            c.title = _make_title(c.hook)
            c.reason = _explain(c, energy)
    return chosen


def _explain(h: Highlight, energy: np.ndarray | None) -> str:
    reasons = []
    lowered = h.hook.lower()
    if any(p in lowered for p in HOOK_PHRASES):
        reasons.append("strong opening hook")
    if "?" in h.hook:
        reasons.append("opens with a question")
    mean_energy, var_energy = _energy(energy, h.start, h.end)
    if mean_energy > 0.55 or var_energy > 0.2:
        reasons.append("high vocal energy")
    reasons.append("self-contained thought")
    return ", ".join(reasons).capitalize() + "."


def _energy_only(energy, duration, count, min_len, max_len) -> list[Highlight]:
    """Fallback for videos without speech: pick the loudest/most dynamic windows."""
    length = min(max(min_len, 30), max_len, max(duration, 1))
    candidates = []
    step = max(length / 3, 2)
    t = 0.0
    while t + length <= duration + 0.01 or not candidates:
        mean_energy, var_energy = _energy(energy, t, t + length)
        candidates.append(Highlight(
            start=round(t, 2), end=round(min(t + length, duration), 2),
            title=f"Moment at {int(t // 60)}:{int(t % 60):02d}",
            reason="High audio/visual activity.", score=mean_energy + 2 * var_energy,
        ))
        t += step
        if t >= duration:
            break
    chosen = _select(candidates, count)
    for i, c in enumerate(chosen):
        c.score = round(90 - i * 5)
    return chosen


# --------------------------------------------------------------------------
# LLM scoring
# --------------------------------------------------------------------------

PROMPT = """You are an expert short-form video editor (TikTok, Reels, YouTube Shorts).
Below is a timestamped transcript of a long video. Pick the {count} best moments to
turn into standalone viral clips.

Rules:
- Each clip must be between {min_len} and {max_len} seconds long.
- Each clip must make sense on its own: start at the beginning of a sentence with a
  strong hook, and end on a complete thought / punchline.
- Clips must not overlap.
- Prefer surprising insights, emotional moments, strong opinions, stories, humour,
  actionable tips and quotable lines.

Return ONLY JSON in this exact shape:
{{"clips": [{{"start": <seconds>, "end": <seconds>, "title": "<catchy title, max 8 words>",
"hook": "<the opening line>", "reason": "<why this will perform well, one sentence>",
"score": <virality score 0-100>}}]}}

Transcript (format: [start-end] text):
{transcript}
"""


def _transcript_for_prompt(
    transcript: dict,
    energy: np.ndarray | None,
    duration: float,
    count: int,
    min_len: float,
    max_len: float,
    max_chars: int = 120_000,
) -> str:
    sentences = _sentences(transcript)
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in sentences]
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text

    # For very long videos (e.g. 30+ hours), pre-filter the top candidate windows across
    # the entire timeline so the LLM sees moments from start to finish without truncation.
    shortlist = heuristic_highlights(
        transcript, energy, duration, count=max(count * 6, 40), min_len=min_len, max_len=max_len
    )
    shortlist.sort(key=lambda h: h.start)
    blocks: list[str] = []
    for h in shortlist:
        seg_lines = [
            f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}"
            for s in sentences
            if s["end"] >= h.start and s["start"] <= h.end
        ]
        if seg_lines:
            blocks.append("\n".join(seg_lines))
    return "\n---\n".join(blocks)[:max_chars]


def _call_gemini(prompt: str) -> str:
    response = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json={
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai(prompt: str) -> str:
    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={
            "model": OPENAI_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.4,
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def llm_provider() -> str | None:
    if GEMINI_API_KEY:
        return "gemini"
    if OPENAI_API_KEY:
        return "openai"
    return None


def _snap(value: float, boundaries: list[float]) -> float:
    if not boundaries:
        return value
    return min(boundaries, key=lambda b: abs(b - value))


def llm_highlights(transcript, energy, duration, count, min_len, max_len) -> list[Highlight]:
    provider = llm_provider()
    if provider is None:
        return []

    prompt = PROMPT.format(
        count=count, min_len=min_len, max_len=max_len,
        transcript=_transcript_for_prompt(transcript, energy, duration, count, min_len, max_len),
    )
    raw = _call_gemini(prompt) if provider == "gemini" else _call_openai(prompt)
    raw = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.M).strip()
    data = json.loads(raw)
    items = data.get("clips", data) if isinstance(data, dict) else data

    sentences = _sentences(transcript)
    starts = [s["start"] for s in sentences]
    ends = [s["end"] for s in sentences]

    highlights: list[Highlight] = []
    for item in items:
        try:
            start = _snap(float(item["start"]), starts)
            end = _snap(float(item["end"]), ends)
        except (KeyError, TypeError, ValueError):
            continue
        start = max(0.0, start)
        end = min(duration, end)
        if end - start < min_len * 0.75:
            end = min(duration, start + min_len)
        if end - start > max_len * 1.15:
            end = start + max_len
        if end <= start:
            continue
        highlights.append(Highlight(
            start=round(start, 2), end=round(end, 2),
            title=str(item.get("title") or "Highlight")[:100],
            hook=str(item.get("hook") or "")[:200],
            reason=str(item.get("reason") or "")[:300],
            score=float(item.get("score") or 80),
        ))

    return _select(highlights, count)


# --------------------------------------------------------------------------


def find_highlights(transcript, energy, duration, count, min_len, max_len) -> tuple[list[Highlight], str]:
    """Return (highlights, method)."""
    # Very short videos: never ask for clips longer than the video itself.
    max_len = min(max_len, max(duration, 1))
    min_len = min(min_len, max_len * 0.8)

    provider = llm_provider()
    if provider and transcript.get("segments"):
        try:
            highlights = llm_highlights(transcript, energy, duration, count, min_len, max_len)
            if highlights:
                return sorted(highlights, key=lambda h: h.score, reverse=True), provider
        except Exception as exc:  # network / quota / parsing errors
            log.warning("LLM highlight detection failed, using heuristic: %s", exc)

    highlights = heuristic_highlights(transcript, energy, duration, count, min_len, max_len)
    return highlights, "heuristic"
