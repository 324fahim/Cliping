"""Animated word-by-word captions as an ASS subtitle file (burned in by FFmpeg)."""

import re
from pathlib import Path

STYLES = {
    # name: (font, primary colour, highlight colour, outline colour, border style, outline, shadow, uppercase)
    "bold": {
        "font": "Arial Black", "primary": "&H00FFFFFF", "highlight": "&H0000E6FF",
        "outline": "&H00000000", "back": "&H80000000", "border_style": 1,
        "outline_w": 0.11, "shadow": 0.03, "uppercase": True, "size": 0.075, "pop": 115,
    },
    "minimal": {
        "font": "Arial", "primary": "&H00FFFFFF", "highlight": "&H00FFFFFF",
        "outline": "&H00000000", "back": "&H99000000", "border_style": 3,
        "outline_w": 0.18, "shadow": 0.0, "uppercase": False, "size": 0.055, "pop": 100,
        "dim": "&H00B4B4B4",
    },
    "neon": {
        "font": "Arial Black", "primary": "&H00FFFFFF", "highlight": "&H0066FF33",
        "outline": "&H00A0129B", "back": "&H00000000", "border_style": 1,
        "outline_w": 0.09, "shadow": 0.0, "uppercase": True, "size": 0.07, "pop": 112,
        "glow": True,
    },
}


def _ts(seconds: float) -> str:
    seconds = max(seconds, 0)
    hours = int(seconds // 3600)
    minutes = int(seconds % 3600 // 60)
    secs = seconds % 60
    return f"{hours}:{minutes:02d}:{secs:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def _chunk_words(words: list[dict], max_words: int, max_chars: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        gap = word["start"] - current[-1]["end"] if current else 0
        length = sum(len(w["word"]) + 1 for w in current) + len(word["word"])
        if current and (len(current) >= max_words or length > max_chars or gap > 0.6):
            chunks.append(current)
            current = []
        current.append(word)
        if re.search(r"[.!?,;:]$", word["word"]):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def build_ass(
    words: list[dict],
    clip_start: float,
    clip_end: float,
    width: int,
    height: int,
    style_name: str = "bold",
) -> str:
    style = STYLES.get(style_name, STYLES["bold"])
    vertical = height > width
    base = min(width, height) if not vertical else width
    font_size = round(base * style["size"] * (1.0 if vertical else 0.75))
    outline = max(1, round(font_size * style["outline_w"]))
    shadow = round(font_size * style["shadow"])
    margin_v = round(height * (0.22 if vertical else 0.08))
    margin_h = round(width * 0.06)
    max_chars = 18 if vertical else 32
    max_words = 3 if vertical else 5

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{style["font"]},{font_size},{style["primary"]},{style["highlight"]},{style["outline"]},{style["back"]},-1,0,0,0,100,100,0,0,{style["border_style"]},{outline},{shadow},2,{margin_h},{margin_h},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    # Make times relative to the clip and drop words outside it.
    relative = [
        {**w, "start": max(w["start"] - clip_start, 0), "end": min(w["end"], clip_end) - clip_start}
        for w in words
        if w["end"] > clip_start and w["start"] < clip_end
    ]

    events: list[str] = []
    glow = "\\blur3" if style.get("glow") else ""
    for chunk in _chunk_words(relative, max_words, max_chars):
        texts = [_escape(w["word"].upper() if style["uppercase"] else w["word"]) for w in chunk]
        chunk_end = chunk[-1]["end"] + 0.15
        for i, word in enumerate(chunk):
            start = word["start"]
            end = chunk[i + 1]["start"] if i + 1 < len(chunk) else chunk_end
            if end - start < 0.05:
                continue
            parts = []
            for j, text in enumerate(texts):
                if j == i:
                    pop = style["pop"]
                    anim = (
                        f"\\fscx{pop}\\fscy{pop}\\t(0,90,\\fscx100\\fscy100)" if pop != 100 else ""
                    )
                    parts.append(f"{{\\c{style['highlight']}{anim}{glow}}}{text}{{\\r}}")
                elif "dim" in style:
                    parts.append(f"{{\\c{style['dim']}}}{text}{{\\r}}")
                else:
                    parts.append(text)
            line = " ".join(parts)
            events.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Caption,,0,0,0,,{line}")

    return header + "\n".join(events) + "\n"


def write_ass(path: Path, **kwargs) -> Path:
    path.write_text(build_ass(**kwargs), encoding="utf-8")
    return path


def build_srt(words: list[dict], clip_start: float, clip_end: float) -> str:
    def stamp(seconds: float) -> str:
        ms = int(round(max(seconds, 0) * 1000))
        return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"

    relative = [
        {**w, "start": max(w["start"] - clip_start, 0), "end": min(w["end"], clip_end) - clip_start}
        for w in words
        if w["end"] > clip_start and w["start"] < clip_end
    ]
    blocks = []
    for n, chunk in enumerate(_chunk_words(relative, 7, 42), start=1):
        text = " ".join(w["word"] for w in chunk)
        blocks.append(f"{n}\n{stamp(chunk[0]['start'])} --> {stamp(chunk[-1]['end'])}\n{text}\n")
    return "\n".join(blocks)
