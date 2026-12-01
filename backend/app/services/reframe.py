"""Smart reframing: crop a video to a new aspect ratio, following faces."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("clipforge.reframe")

ASPECTS = {"9:16": 9 / 16, "1:1": 1.0, "16:9": 16 / 9}
TARGET_SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


@dataclass
class CropPlan:
    crop_w: int
    crop_h: int
    out_w: int
    out_h: int
    x_expr: str
    y_expr: str
    needs_crop: bool
    tracked: bool


def output_size(src_w: int, src_h: int, aspect: str) -> tuple[int, int, int, int]:
    """Return (crop_w, crop_h, out_w, out_h)."""
    ratio = ASPECTS[aspect]
    if src_w / src_h > ratio:
        crop_h, crop_w = src_h, src_h * ratio
    else:
        crop_w, crop_h = src_w, src_w / ratio
    crop_w, crop_h = _even(crop_w), _even(crop_h)

    target_w, target_h = TARGET_SIZES[aspect]
    scale = min(1.0, target_h / crop_h, target_w / crop_w)
    # Upscale small crops a bit so captions look sharp, but never past target size.
    if crop_h < target_h * 0.66:
        scale = min(target_h * 0.66 / crop_h, target_w / crop_w)
    return crop_w, crop_h, _even(crop_w * scale), _even(crop_h * scale)


def _detect_faces(
    video_path: Path, src_w: int, src_h: int, start: float, end: float, fps: float = 2.0
) -> list[tuple[float, float, float] | None]:
    """Sample frames via fast FFmpeg input-seek and return (cx, cy, size) in 0..1 coords."""
    import subprocess
    import cv2

    duration = max(end - start, 0.5)
    sw = 480
    sh = _even(src_h * (sw / max(src_w, 1)))
    frame_bytes = sw * sh
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}",
            "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-vf", f"fps={fps},scale={sw}:{sh}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    profile = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
    min_size = max(int(min(sw, sh) * 0.07), 20)

    results: list[tuple[float, float, float] | None] = []
    previous: tuple[float, float, float] | None = None
    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            gray = cv2.equalizeHist(np.frombuffer(raw, dtype=np.uint8).reshape((sh, sw)))
            faces = cascade.detectMultiScale(gray, 1.15, 5, minSize=(min_size, min_size))
            if len(faces) == 0:
                faces = profile.detectMultiScale(gray, 1.15, 5, minSize=(min_size, min_size))

            if len(faces) == 0:
                results.append(None)
                continue

            candidates = [((x + fw / 2) / sw, (y + fh / 2) / sh, fw / sw) for x, y, fw, fh in faces]
            if previous is not None:
                best = max(candidates, key=lambda c: c[2] * 3 - abs(c[0] - previous[0]))
            else:
                best = max(candidates, key=lambda c: c[2])
            previous = best
            results.append(best)
    finally:
        proc.kill()
        proc.wait()

    return results


def _smooth_track(samples: list[float | None], default: float, dead_zone: float) -> list[float]:
    """Fill gaps, then move the virtual camera only when the subject leaves a dead zone."""
    filled: list[float] = []
    last = next((s for s in samples if s is not None), default)
    for s in samples:
        last = s if s is not None else last
        filled.append(last)
    if not filled:
        return []

    # Median filter removes single-frame false detections.
    arr = np.array(filled)
    k = 2
    med = np.array([np.median(arr[max(0, i - k): i + k + 1]) for i in range(len(arr))])

    camera = [float(med[0])]
    for value in med[1:]:
        current = camera[-1]
        if abs(value - current) > dead_zone:
            current = current + (value - current) * 0.6
        camera.append(current)
    return camera


def _piecewise_expr(times: list[float], values: list[float]) -> str:
    """Build an FFmpeg expression interpolating linearly between keyframes."""
    # Drop redundant keyframes (value unchanged) to keep the expression short.
    keep_t, keep_v = [times[0]], [values[0]]
    for i in range(1, len(times)):
        is_last = i == len(times) - 1
        if abs(values[i] - keep_v[-1]) >= 2 or is_last:
            if abs(values[i - 1] - keep_v[-1]) < 2 and times[i - 1] > keep_t[-1]:
                keep_t.append(times[i - 1])
                keep_v.append(keep_v[-1])
            keep_t.append(times[i])
            keep_v.append(values[i])

    # Limit nesting depth for very long clips.
    if len(keep_t) > 150:
        idx = np.linspace(0, len(keep_t) - 1, 150).astype(int)
        keep_t = [keep_t[i] for i in idx]
        keep_v = [keep_v[i] for i in idx]

    if len(keep_t) == 1 or all(abs(v - keep_v[0]) < 2 for v in keep_v):
        return str(int(round(keep_v[0])))

    expr = str(int(round(keep_v[-1])))
    for i in range(len(keep_t) - 2, -1, -1):
        t0, t1 = keep_t[i], keep_t[i + 1]
        v0, v1 = int(round(keep_v[i])), int(round(keep_v[i + 1]))
        if t1 - t0 <= 0:
            continue
        segment = f"{v0}+({v1 - v0})*(t-{t0:.3f})/{t1 - t0:.3f}" if v0 != v1 else f"{v0}"
        expr = f"if(lt(t,{t1:.3f}),{segment},{expr})"
    return expr


def plan_crop(
    video_path: Path,
    src_w: int,
    src_h: int,
    start: float,
    end: float,
    aspect: str,
    face_tracking: bool = True,
) -> CropPlan:
    crop_w, crop_h, out_w, out_h = output_size(src_w, src_h, aspect)
    needs_crop = crop_w < src_w - 2 or crop_h < src_h - 2

    center_x = str((src_w - crop_w) // 2)
    center_y = str((src_h - crop_h) // 2)
    if not needs_crop:
        return CropPlan(crop_w, crop_h, out_w, out_h, "0", "0", False, False)
    if not face_tracking:
        return CropPlan(crop_w, crop_h, out_w, out_h, center_x, center_y, True, False)

    try:
        samples = _detect_faces(video_path, src_w, src_h, start, end)
    except Exception as exc:  # OpenCV missing or decoding problem
        log.warning("Face tracking unavailable, using center crop: %s", exc)
        samples = []

    detected = [s for s in samples if s is not None]
    if len(detected) < max(2, len(samples) * 0.1):
        return CropPlan(crop_w, crop_h, out_w, out_h, center_x, center_y, True, False)

    interval = 0.5
    times = [i * interval for i in range(len(samples))]

    def axis_expr(axis: int, src: int, crop: int) -> str:
        max_offset = src - crop
        if max_offset <= 0:
            return "0"
        track = _smooth_track(
            [s[axis] if s else None for s in samples], 0.5, dead_zone=(crop / src) * 0.18
        )
        values = [float(np.clip(c * src - crop / 2, 0, max_offset)) for c in track]
        return _piecewise_expr(times, values)

    x_expr = axis_expr(0, src_w, crop_w) if crop_w < src_w else "0"
    y_expr = axis_expr(1, src_h, crop_h) if crop_h < src_h else "0"
    return CropPlan(crop_w, crop_h, out_w, out_h, x_expr, y_expr, True, True)
