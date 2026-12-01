# ClipForge

AI-powered video clipping. Upload a long video (or paste a YouTube link) and ClipForge will:

1. **Transcribe** it locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (word-level timestamps, no API key needed)
2. **Find the best moments** with an LLM (Gemini / OpenAI, if you set a key), or with the built-in scorer (hooks, emotion, questions, speech density, audio energy)
3. **Reframe** to 9:16, 1:1 or 16:9 with **face tracking** (OpenCV)
4. **Burn in animated word-by-word captions** (Bold / Minimal / Neon), plus an `.srt` file
5. Save everything to a **project history** (SQLite) where you can preview, download, re-generate or delete

```
frontend/  Next.js 16 + Tailwind 4 (UI)
backend/   FastAPI + FFmpeg + faster-whisper + OpenCV + yt-dlp
```

## Requirements

- Python 3.11+ (tested on 3.13)
- Node.js 20+
- FFmpeg + FFprobe on your `PATH` (with libx264 and libass, which the standard Windows "full" builds include): `winget install Gyan.FFmpeg`

## Setup

```powershell
# Backend
cd backend
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # optional: add GEMINI_API_KEY or OPENAI_API_KEY

# Frontend
cd ..\frontend
npm install
```

## Run

Double-click `start.bat` in the project root, or run the two parts by hand:

```powershell
# Terminal 1: API on http://localhost:8000 (docs at /docs)
cd backend
venv\Scripts\python -m uvicorn app.main:app --reload --port 8000

# Terminal 2: UI on http://localhost:3000
cd frontend
npm run dev
```

The first transcription downloads the Whisper model (~150 MB for `base`). Set
`WHISPER_MODEL=small` in `backend/.env` for better accuracy, or `tiny` for speed.

## API

| Method | Path | Description |
| --- | --- | --- |
| POST | `/api/videos/upload` | multipart `file`, optional `options` (JSON) and `auto_process` |
| POST | `/api/videos/import` | `{ "url": "...", "options": {...} }`, downloads with yt-dlp |
| GET | `/api/videos` | Project history |
| GET | `/api/videos/{id}` | Status, progress and clips |
| GET | `/api/videos/{id}/transcript` | Full transcript with word timings |
| POST | `/api/videos/{id}/process` | Re-generate clips with new options |
| DELETE | `/api/videos/{id}` | Delete a project and its files |
| GET | `/api/clips/{id}/download` | Download a rendered clip |
| GET | `/api/system/status` | Which capabilities are available |

Processing options: `num_clips` (1–50), `min_duration` / `max_duration` (seconds),
`aspect_ratio` (`9:16` \| `1:1` \| `16:9`), `captions`, `caption_style`
(`bold` \| `minimal` \| `neon`), `face_tracking`, `language` (e.g. `en`, or `null` for auto).

Supports long-form videos (30+ hours / up to 50 GB by default) by streaming audio in 30-minute chunks, caching transcripts for fast regeneration, and using FFmpeg fast-seek for face tracking.

## Storage

Everything lives in `backend/storage/`: `uploads/` (source videos), `clips/<video_id>/`
(clips, thumbnails, subtitles) and `clipforge.db` (SQLite).
