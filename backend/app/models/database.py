"""Tiny SQLite persistence layer (stdlib only)."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from app.core.config import DB_PATH

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,          -- 'upload' | 'url'
    source_url TEXT,
    filename TEXT,                      -- stored file name inside uploads/
    size_bytes INTEGER,
    metadata TEXT,                      -- JSON
    status TEXT NOT NULL,               -- see VideoStatus
    stage TEXT,
    progress REAL NOT NULL DEFAULT 0,
    error TEXT,
    options TEXT,                       -- JSON processing options
    transcript TEXT,                    -- JSON transcript (segments + words)
    highlight_method TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    title TEXT NOT NULL,
    reason TEXT,
    hook TEXT,
    score REAL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    transcript TEXT,
    filename TEXT,
    thumbnail TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clips_video ON clips(video_id);
"""

JSON_FIELDS = {"metadata", "options", "transcript"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    with _lock:
        connection = _connect()
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()


def init_db() -> None:
    with get_db() as db:
        db.executescript(SCHEMA)
        # Anything that was mid-processing when the server stopped can't resume.
        db.execute(
            "UPDATE videos SET status='failed', error='Processing was interrupted "
            "(server restarted).', updated_at=? "
            "WHERE status IN ('queued','downloading','processing')",
            (now_iso(),),
        )


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for field in JSON_FIELDS & data.keys():
        if data[field]:
            data[field] = json.loads(data[field])
    return data


def _encode(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value) if key in JSON_FIELDS and value is not None else value
        for key, value in values.items()
    }


# ---------------------------------------------------------------- videos


def create_video(**fields: Any) -> dict[str, Any]:
    timestamp = now_iso()
    fields = _encode({"progress": 0, **fields, "created_at": timestamp, "updated_at": timestamp})
    columns = ", ".join(fields)
    placeholders = ", ".join("?" for _ in fields)
    with get_db() as db:
        db.execute(f"INSERT INTO videos ({columns}) VALUES ({placeholders})", list(fields.values()))
    return get_video(fields["id"])  # type: ignore[return-value]


def update_video(video_id: str, **fields: Any) -> None:
    fields = _encode({**fields, "updated_at": now_iso()})
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with get_db() as db:
        db.execute(
            f"UPDATE videos SET {assignments} WHERE id = ?", [*fields.values(), video_id]
        )


VIDEO_COLUMNS_NO_TRANSCRIPT = (
    "id, title, source_type, source_url, filename, size_bytes, metadata, "
    "status, stage, progress, error, options, highlight_method, created_at, updated_at"
)


def get_video(video_id: str, include_transcript: bool = False) -> dict[str, Any] | None:
    cols = "*" if include_transcript else VIDEO_COLUMNS_NO_TRANSCRIPT
    with get_db() as db:
        row = db.execute(f"SELECT {cols} FROM videos WHERE id = ?", (video_id,)).fetchone()
    return _row_to_dict(row)


def list_videos(limit: int = 100) -> list[dict[str, Any]]:
    prefixed = ", ".join(f"v.{col.strip()}" for col in VIDEO_COLUMNS_NO_TRANSCRIPT.split(","))
    with get_db() as db:
        rows = db.execute(
            f"SELECT {prefixed}, (SELECT COUNT(*) FROM clips c WHERE c.video_id = v.id "
            "AND c.status = 'ready') AS clip_count, "
            "(SELECT c.thumbnail FROM clips c WHERE c.video_id = v.id AND "
            "c.thumbnail IS NOT NULL ORDER BY c.idx LIMIT 1) AS cover "
            "FROM videos v ORDER BY v.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(row) for row in rows if row is not None]  # type: ignore[misc]


def delete_video(video_id: str) -> None:
    with get_db() as db:
        db.execute("DELETE FROM clips WHERE video_id = ?", (video_id,))
        db.execute("DELETE FROM videos WHERE id = ?", (video_id,))


# ----------------------------------------------------------------- clips


def create_clip(**fields: Any) -> None:
    fields = {**fields, "created_at": now_iso()}
    columns = ", ".join(fields)
    placeholders = ", ".join("?" for _ in fields)
    with get_db() as db:
        db.execute(f"INSERT INTO clips ({columns}) VALUES ({placeholders})", list(fields.values()))


def update_clip(clip_id: str, **fields: Any) -> None:
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with get_db() as db:
        db.execute(f"UPDATE clips SET {assignments} WHERE id = ?", [*fields.values(), clip_id])


def get_clip(clip_id: str) -> dict[str, Any] | None:
    with get_db() as db:
        row = db.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return dict(row) if row is not None else None


def list_clips(video_id: str) -> list[dict[str, Any]]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM clips WHERE video_id = ? ORDER BY idx", (video_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_clips(video_id: str) -> None:
    with get_db() as db:
        db.execute("DELETE FROM clips WHERE video_id = ?", (video_id,))
