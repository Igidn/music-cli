"""Persistence for auto-next-v2: embeddings and the feedback log.

Lives in the same ``music-cli.db`` as play history and settings (schema
v3, see ``core/db.py``). Mirrors ``PlayHistoryStore``: an injectable path
and a lazily opened connection, so importing this module never touches the
disk, let alone torch.
"""

from __future__ import annotations

import os
import sqlite3
import struct
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from ..core.db import open_db_with_recovery
from ..core.paths import config_dir
from ..storage.state import STATE_DB_FILENAME
from .rank import FeedbackEvent, latest_ratings

_FLOAT32 = struct.Struct("f")


def _pack(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector) if vector else b""


def _unpack(blob: bytes, dim: int) -> tuple[float, ...]:
    if dim <= 0 or len(blob) < dim * _FLOAT32.size:
        return ()
    return struct.unpack(f"<{dim}f", blob[: dim * _FLOAT32.size])


class AutoNextV2Store:
    """SQLite-backed embeddings plus the append-only feedback log."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else config_dir() / STATE_DB_FILENAME
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    # -- embeddings ------------------------------------------------------

    def upsert_embedding(
        self,
        video_id: str,
        model_id: str,
        embedding: Sequence[float],
        *,
        should_store: Callable[[], bool] | None = None,
    ) -> bool:
        """Store (or replace) one track's embedding for ``model_id``.

        ``should_store``, when given, is re-checked under the store lock
        before SQLite is touched: a cancelled write (feature disabled /
        purged mid-embed) is atomic with :meth:`purge` under the same
        lock, so it can neither resurrect purged rows nor reopen a closed
        connection. Returns whether the embedding was stored.
        """
        vector = tuple(float(value) for value in embedding)
        with self._lock:
            if should_store is not None and not should_store():
                return False
            conn = self._ensure_open()
            conn.execute(
                """
                INSERT INTO track_embeddings
                    (video_id, model_id, dim, embedding, embedded_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(video_id, model_id) DO UPDATE SET
                    dim = excluded.dim,
                    embedding = excluded.embedding,
                    embedded_at = excluded.embedded_at
                """,
                (video_id, model_id, len(vector), _pack(vector), time.time()),
            )
            conn.commit()
            return True

    def get_embedding(
        self, video_id: str, model_id: str | None = None
    ) -> tuple[float, ...] | None:
        """One track's embedding (newest model row when ``model_id`` is None)."""
        with self._lock:
            conn = self._ensure_open()
            if model_id is not None:
                row = conn.execute(
                    "SELECT dim, embedding FROM track_embeddings "
                    "WHERE video_id = ? AND model_id = ?",
                    (video_id, model_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT dim, embedding FROM track_embeddings "
                    "WHERE video_id = ? ORDER BY embedded_at DESC LIMIT 1",
                    (video_id,),
                ).fetchone()
        return _unpack(row["embedding"], row["dim"]) if row is not None else None

    def has_embedding(self, video_id: str, model_id: str) -> bool:
        with self._lock:
            row = (
                self._ensure_open()
                .execute(
                    "SELECT 1 FROM track_embeddings "
                    "WHERE video_id = ? AND model_id = ?",
                    (video_id, model_id),
                )
                .fetchone()
            )
        return row is not None

    def all_embeddings(
        self, model_id: str | None = None
    ) -> dict[str, tuple[float, ...]]:
        """Every stored embedding, keyed by video id.

        With ``model_id`` given, only that model's rows (the normal case:
        a single pinned model). Without it, the newest row per track wins.
        """
        with self._lock:
            conn = self._ensure_open()
            if model_id is not None:
                rows = conn.execute(
                    "SELECT video_id, dim, embedding FROM track_embeddings "
                    "WHERE model_id = ?",
                    (model_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT video_id, dim, embedding FROM track_embeddings "
                    "ORDER BY embedded_at DESC"
                ).fetchall()
        embeddings: dict[str, tuple[float, ...]] = {}
        for row in rows:
            embeddings.setdefault(
                row["video_id"], _unpack(row["embedding"], row["dim"])
            )
        return {vid: vec for vid, vec in embeddings.items() if vec}

    def embedding_count(self, model_id: str | None = None) -> int:
        with self._lock:
            conn = self._ensure_open()
            if model_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM track_embeddings WHERE model_id = ?",
                    (model_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM track_embeddings"
                ).fetchone()
        return int(row["n"]) if row is not None else 0

    # -- feedback --------------------------------------------------------

    def record_feedback(
        self,
        video_id: str,
        kind: str,
        *,
        listened_seconds: float | None = None,
        duration: float | None = None,
        created_at: float | None = None,
    ) -> FeedbackEvent:
        """Append one event to the feedback log."""
        event = FeedbackEvent(
            video_id=video_id,
            kind=kind,
            listened_seconds=listened_seconds,
            duration=duration,
            created_at=time.time() if created_at is None else created_at,
        )
        with self._lock:
            conn = self._ensure_open()
            conn.execute(
                "INSERT INTO feedback_events "
                "(video_id, kind, listened_seconds, duration, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    event.video_id,
                    event.kind,
                    event.listened_seconds,
                    event.duration,
                    event.created_at,
                ),
            )
            conn.commit()
        return event

    def feedback_events(
        self, video_id: str | None = None, *, limit: int | None = None
    ) -> list[FeedbackEvent]:
        """Logged events oldest-first (optionally one track's, optionally capped
        to the most recent ``limit``)."""
        with self._lock:
            conn = self._ensure_open()
            if video_id is not None:
                rows = conn.execute(
                    "SELECT * FROM feedback_events WHERE video_id = ? ORDER BY id ASC",
                    (video_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback_events ORDER BY id ASC"
                ).fetchall()
        events = [self._event_from_row(row) for row in rows]
        return events[-limit:] if limit else events

    def latest_rating(self, video_id: str) -> str | None:
        """``"like"`` / ``"dislike"`` / ``None`` for one track."""
        return latest_ratings(self.feedback_events(video_id)).get(video_id)

    def latest_ratings(self) -> dict[str, str]:
        return latest_ratings(self.feedback_events())

    def rating_counts(self) -> dict[str, int]:
        counts = {"like": 0, "dislike": 0}
        for rating in self.latest_ratings().values():
            counts[rating] = counts.get(rating, 0) + 1
        return counts

    def prune_implicit_feedback(self, before: float) -> int:
        """Delete implicit (``skip``/``complete``) events older than ``before``.

        Explicit ``like``/``dislike``/``clear`` rows are never pruned, so
        ratings survive pruning. Returns how many rows were deleted.
        """
        with self._lock:
            conn = self._ensure_open()
            cursor = conn.execute(
                "DELETE FROM feedback_events "
                "WHERE kind IN ('skip', 'complete') AND created_at < ?",
                (before,),
            )
            conn.commit()
            return int(cursor.rowcount)

    def purge(self) -> None:
        """Delete every embedding and feedback row (auto-next-v2 disable --purge)."""
        with self._lock:
            conn = self._ensure_open()
            conn.execute("DELETE FROM track_embeddings")
            conn.execute("DELETE FROM feedback_events")
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _ensure_open(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = open_db_with_recovery(self.path)
        return self._conn

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> FeedbackEvent:
        return FeedbackEvent(
            video_id=row["video_id"],
            kind=row["kind"],
            listened_seconds=row["listened_seconds"],
            duration=row["duration"],
            created_at=row["created_at"],
        )
