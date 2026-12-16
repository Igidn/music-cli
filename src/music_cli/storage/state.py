"""Persistence for play history and player settings.

Everything lives in a single SQLite database (``music-cli.db`` in the
config directory, WAL mode):

* ``play_history`` — every track the user has played, with a running
  ``played`` counter and the last time it was heard. The most recent
  entry is what playback resumes from on startup, and the counters are
  the raw material for future year-in-review-style features.
* ``settings`` — persistent player preferences (volume, muted, loop) and
  small app flags, stored as text key/value.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ..core.db import open_db_with_recovery
from ..core.paths import config_dir

STATE_DB_FILENAME = "music-cli.db"

SETTING_VOLUME = "volume"
SETTING_MUTED = "muted"
SETTING_LOOP = "loop"
SETTING_AUTO_NEXT = "auto_next"
SETTING_AUTO_NEXT_V2 = "auto_next_v2_enabled"
SETTING_THEME = "theme"
SETTING_DISCORD_RPC = "discord_rpc_enabled"
SETTING_DISCORD_RPC_APP_ID = "discord_rpc_application_id"


@dataclass(frozen=True)
class PlayedTrack:
    """One row of play history: a track identity plus its play counts."""

    video_id: str
    title: str
    artists: tuple[str, ...] = ()
    duration: float | None = None
    played: int = 1
    last_played: float | None = None


@dataclass(frozen=True)
class DownloadedTrack:
    """One row of the offline-downloads index (a local, non-synced playlist)."""

    video_id: str
    title: str
    artists: tuple[str, ...] = ()
    duration: float | None = None
    downloaded_at: float | None = None


class PlayHistoryStore:
    """SQLite-backed play history, one row per track with a play counter."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else config_dir() / STATE_DB_FILENAME
        self._conn: sqlite3.Connection | None = None

    def record(self, track: PlayedTrack) -> None:
        """Record a playback of ``track``, bumping its counter.

        Every playback counts — a manual play, an auto-next play, and a
        loop repeat alike — and refreshes the track's last-played time.
        """
        conn = self._ensure_open()
        now = time.time()
        conn.execute(
            """
            INSERT INTO play_history
                (video_id, title, artists, duration, played, last_played)
            VALUES (?, ?, ?, ?, 1, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                -- A placeholder title (the video id itself, from a poisoned
                -- cache entry) must never overwrite real metadata.
                title = CASE
                    WHEN excluded.title = excluded.video_id
                    THEN play_history.title ELSE excluded.title END,
                artists = CASE
                    WHEN excluded.title = excluded.video_id
                    THEN play_history.artists ELSE excluded.artists END,
                duration = COALESCE(excluded.duration, play_history.duration),
                played = play_history.played + 1,
                last_played = excluded.last_played
            """,
            (
                track.video_id,
                track.title or track.video_id,
                json.dumps(list(track.artists)),
                track.duration,
                now,
            ),
        )
        conn.commit()

    def most_recent(self) -> PlayedTrack | None:
        """The most recently played track, for resuming playback."""
        row = (
            self._ensure_open()
            .execute("SELECT * FROM play_history ORDER BY last_played DESC LIMIT 1")
            .fetchone()
        )
        return self._from_row(row) if row is not None else None

    def top(self, limit: int = 50) -> list[PlayedTrack]:
        """The most-played tracks, highest count first."""
        rows = (
            self._ensure_open()
            .execute(
                "SELECT * FROM play_history ORDER BY played DESC, last_played DESC "
                "LIMIT ?",
                (limit,),
            )
            .fetchall()
        )
        return [self._from_row(row) for row in rows]

    def recent(self, limit: int = 15) -> list[PlayedTrack]:
        """The most recently played tracks, newest first.

        One row per track (``record`` upserts on ``video_id``), so this is
        already deduplicated — a repeated track simply moves to the top.
        """
        rows = (
            self._ensure_open()
            .execute(
                "SELECT * FROM play_history ORDER BY last_played DESC LIMIT ?",
                (limit,),
            )
            .fetchall()
        )
        return [self._from_row(row) for row in rows]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = self._open_database()
            self._conn = conn
        return self._conn

    def _open_database(self) -> sqlite3.Connection:
        return open_db_with_recovery(self.path)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> PlayedTrack:
        try:
            artists = json.loads(row["artists"] or "[]")
        except ValueError:
            artists = []
        return PlayedTrack(
            video_id=row["video_id"],
            title=row["title"] or row["video_id"],
            artists=tuple(a for a in artists if isinstance(a, str)),
            duration=row["duration"],
            played=row["played"] or 1,
            last_played=row["last_played"],
        )


class DownloadsStore:
    """SQLite-backed index of tracks downloaded for offline listening.

    Behaves like a playlist that never syncs to YouTube Music: the audio
    file lives in the audio cache (pinned so it isn't evicted) and this
    index remembers the metadata so the Downloads list can render offline.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else config_dir() / STATE_DB_FILENAME
        self._conn: sqlite3.Connection | None = None

    def record(
        self,
        video_id: str,
        title: str,
        artists: tuple[str, ...] = (),
        duration: float | None = None,
    ) -> None:
        """Record (or refresh) a downloaded track, moving it to the top."""
        conn = self._ensure_open()
        conn.execute(
            """
            INSERT INTO downloads (video_id, title, artists, duration, downloaded_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                title = excluded.title,
                artists = excluded.artists,
                duration = excluded.duration,
                downloaded_at = excluded.downloaded_at
            """,
            (
                video_id,
                title or video_id,
                json.dumps(list(artists)),
                duration,
                time.time(),
            ),
        )
        conn.commit()

    def recent(self, limit: int = 100) -> list[DownloadedTrack]:
        """All downloaded tracks, newest first (same shape as playlists)."""
        rows = (
            self._ensure_open()
            .execute(
                "SELECT * FROM downloads ORDER BY downloaded_at DESC LIMIT ?", (limit,)
            )
            .fetchall()
        )
        return [self._from_row(row) for row in rows]

    def remove(self, video_id: str) -> None:
        """Forget ``video_id`` (the audio file is removed by the cache)."""
        conn = self._ensure_open()
        conn.execute("DELETE FROM downloads WHERE video_id = ?", (video_id,))
        conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = open_db_with_recovery(self.path)
        return self._conn

    @staticmethod
    def _from_row(row: sqlite3.Row) -> DownloadedTrack:
        try:
            artists = json.loads(row["artists"] or "[]")
        except ValueError:
            artists = []
        return DownloadedTrack(
            video_id=row["video_id"],
            title=row["title"] or row["video_id"],
            artists=tuple(a for a in artists if isinstance(a, str)),
            duration=row["duration"],
            downloaded_at=row["downloaded_at"],
        )


class SettingsStore:
    """SQLite-backed key/value settings (player prefs and app flags)."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else config_dir() / STATE_DB_FILENAME
        self._conn: sqlite3.Connection | None = None

    def get(self, key: str, default: str | None = None) -> str | None:
        row = (
            self._ensure_open()
            .execute("SELECT value FROM settings WHERE key = ?", (key,))
            .fetchone()
        )
        return row["value"] if row is not None else default

    def get_int(self, key: str, default: int = 0) -> int:
        value = self.get(key)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        value = self.get(key)
        if value is None:
            return default
        return value == "1"

    def set(self, key: str, value: str | int | bool) -> None:
        conn = self._ensure_open()
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, "1" if value is True else "0" if value is False else str(value)),
        )
        conn.commit()

    def delete(self, key: str) -> None:
        conn = self._ensure_open()
        conn.execute("DELETE FROM settings WHERE key = ?", (key,))
        conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = open_db_with_recovery(self.path)
        return self._conn
