"""The auto-next-v2 engine: embedder + store, behind the session's DI seam.

A ``AutoNextV2Engine`` is injected into ``PlaybackSession(auto_next_v2_engine=...)`` in
tests (with a fake embedder); in production the session builds a real one
lazily from settings when auto-next-v2 is enabled. Construction loads no
model weights — :class:`~.model.ClapEmbedder` imports torch on first use.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from pathlib import Path

from .model import MODEL_IDLE_UNLOAD_SECONDS, Embedder, model_is_downloaded
from .store import AutoNextV2Store


class AutoNextV2Engine:
    """Owns one embedder and the store its embeddings land in."""

    def __init__(
        self,
        store: AutoNextV2Store,
        embedder: Embedder,
        *,
        ready_check: Callable[[], bool] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self._ready_check = ready_check

    @property
    def model_id(self) -> str:
        return self.embedder.model_id

    def is_ready(self) -> bool:
        """Whether the model weights are present (no weights are loaded)."""
        if self._ready_check is not None:
            return self._ready_check()
        return model_is_downloaded()

    def has_embedding(self, video_id: str) -> bool:
        return self.store.has_embedding(video_id, self.model_id)

    def embed_track(
        self,
        video_id: str,
        path: str | Path,
        *,
        should_store: Callable[[], bool] | None = None,
    ) -> bool:
        """Embed one cached file and store it. False when embedding failed
        (decode/inference errors leave the track unindexed, never raise).

        ``should_store`` is checked before any inference starts and again
        (inside the store, under its lock) immediately before storing, so
        a cancellation that lands mid-embed — disable/purge — never leaves
        a stored embedding behind.
        """
        if should_store is not None and not should_store():
            return False
        try:
            vector = self.embedder.embed_file(path)
        except Exception:  # noqa: BLE001 — embedding must never break playback
            return False
        if not vector:
            return False
        return self.store.upsert_embedding(
            video_id, self.model_id, vector, should_store=should_store
        )

    def unload(self, *, wait: bool = True) -> bool:
        """Release loaded model weights, keeping store and embedder object.

        ``wait=False`` forwards to embedders that support it (quit/disable
        must never block behind an in-flight embedding); embedders whose
        ``unload`` takes no keyword are called plainly. Returns True when
        weights were actually dropped.
        """
        unload = getattr(self.embedder, "unload", None)
        if not callable(unload):
            return False
        try:
            params = inspect.signature(unload).parameters
        except (TypeError, ValueError):
            params = {}
        if "wait" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return bool(unload(wait=wait))
        unload()
        return True

    def unload_if_idle(self, idle_seconds: float = MODEL_IDLE_UNLOAD_SECONDS) -> bool:
        """Release idle loaded weights; False when nothing was unloaded."""
        unload_if_idle = getattr(self.embedder, "unload_if_idle", None)
        if callable(unload_if_idle):
            return bool(unload_if_idle(idle_seconds))
        return False

    def close(self) -> None:
        self.store.close()


def build_engine(
    store: AutoNextV2Store | None = None,
    embedder: Embedder | None = None,
) -> AutoNextV2Engine:
    """The production engine; the real embedder loads lazily on first use."""
    from .model import ClapEmbedder

    return AutoNextV2Engine(store or AutoNextV2Store(), embedder or ClapEmbedder())


def backfill_embeddings(
    cached: Iterable[tuple[str, Path]],
    store: AutoNextV2Store,
    embedder: Embedder,
    *,
    is_enabled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None] | None = None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> int:
    """Embed every cached file that has no embedding yet.

    Re-checks ``is_enabled`` between tracks so ``auto-next-v2 disable`` (which flips
    the setting mid-run) stops the pass, and passes it as the store's
    ``should_store`` predicate so a track whose inference was cancelled
    mid-flight is not stored either. A file that fails to embed is
    reported via ``on_error`` (when given) and skipped — one bad file
    never stops the pass. Returns how many were embedded **and stored**.
    """
    pairs = list(cached)
    done = 0
    for index, (video_id, path) in enumerate(pairs, 1):
        if not is_enabled():
            break
        if not store.has_embedding(video_id, embedder.model_id):
            try:
                vector = embedder.embed_file(path)
            except Exception as exc:  # noqa: BLE001 — skip undecodable files
                if on_error is not None:
                    on_error(video_id, exc)
                vector = []
            if vector and store.upsert_embedding(
                video_id, embedder.model_id, vector, should_store=is_enabled
            ):
                done += 1
        if on_progress is not None:
            on_progress(index, len(pairs), video_id)
    return done
