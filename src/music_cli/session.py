"""The shared playback engine used by the TUI and the headless daemon.

``PlaybackSession`` owns the auto-next engine (manual queue, then the
auto-generated queue, then playlist loop, then a radio refill) plus
play-history recording and settings persistence,
so both frontends behave identically and a single set of preferences
follows the player around.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from .auto_next_v2.rank import (
    cosine,
    diversify_scored,
    latest_ratings,
    preference_vector,
    same_genre_ids,
    scored_auto_next_v2_picks,
)
from .auto_next_v2.store import AutoNextV2Store
from .client import MusicClient
from .core.errors import PlayerError
from .storage.state import (
    SETTING_AUTO_NEXT,
    SETTING_AUTO_NEXT_V2,
    SETTING_LOOP,
    SETTING_MUTED,
    SETTING_VOLUME,
    DownloadedTrack,
    PlayedTrack,
    PlayHistoryStore,
    SettingsStore,
)
from .yt.extract import PlaylistTrack, StreamInfo

logger = logging.getLogger(__name__)

_ON_OFF = ("on", "off", "toggle")

# Listening-outcome thresholds (spec decision 5): a manual next inside both
# bounds is an early skip; reaching the completion fraction counts complete.
SKIP_MAX_SECONDS = 30.0
SKIP_MAX_FRACTION = 0.25
COMPLETE_MIN_FRACTION = 0.9
# How many recently played ids feed the repetition-fatigue penalty.
RECENT_TRACK_LIMIT = 20
# How many auto-next-v2-ranked candidates the Up-Next panel displays.
AUTO_NEXT_V2_QUEUE_DISPLAY_LIMIT = 50
# How many not-yet-embedded YouTube queue tracks one background warming
# pass downloads + embeds (the rest wait for later passes).
AUTO_NEXT_V2_WARM_LIMIT = 8
# Every Nth successful auto-next-v2 play tries liked candidates first
# (counter % AUTO_NEXT_V2_LIKE_EVERY == AUTO_NEXT_V2_LIKE_EVERY - 1): a deterministic
# interleave that mixes already-liked tracks into the reranked queue.
AUTO_NEXT_V2_LIKE_EVERY = 4
# Anti-boring: flat score subtraction when a candidate shares an artist
# with a recently played track (session-side; rank.py stays metadata-free).
SAME_ARTIST_PENALTY = 0.15


def _duration_seconds(raw: Any) -> float | None:
    """Normalize a duration to seconds (numbers pass, "m:ss" parses)."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw >= 0 else None
    if isinstance(raw, str):
        try:
            parts = [int(part) for part in raw.split(":")]
        except ValueError:
            return None
        if len(parts) == 2 and 0 <= parts[1] < 60:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3 and 0 <= parts[1] < 60 and 0 <= parts[2] < 60:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return None


def _load_up_next_safe(
    client: MusicClient,
    video_id: str,
    is_stale: Callable[[], bool] | None = None,
    on_done: Callable[[], None] | None = None,
) -> None:
    """Thread body for the up-next refresh; failures just leave it empty."""
    try:
        client.load_queue(video_id, is_stale=is_stale)
    except PlayerError:
        pass
    if on_done is not None and not (is_stale is not None and is_stale()):
        on_done()


class PlaybackSession:
    """Playback operations on top of ``MusicClient``, with state persisted.

    The client stays dumb (resolve, play, queue); this layer adds the
    policy: what to play when a track ends, what goes into the history,
    and which settings survive a restart.
    """

    def __init__(
        self,
        client: MusicClient,
        history_store: PlayHistoryStore | None = None,
        settings_store: SettingsStore | None = None,
        auto_next_v2_engine: Any | None = None,
    ) -> None:
        self._closed = False
        self.client = client
        self._history = (
            history_store if history_store is not None else PlayHistoryStore()
        )
        self._settings = (
            settings_store if settings_store is not None else SettingsStore()
        )
        # Auto-next v2 engine: injected in tests (fake embedder + tmp store),
        # lazily built from settings in production. ``None`` engine plus the
        # setting off is exactly the pre-auto-next-v2 behaviour. The store is always
        # present (cheap SQLite) so explicit ratings recorded while disabled
        # seed the preference vector for when it is enabled.
        self._auto_next_v2_engine = auto_next_v2_engine
        self._auto_next_v2_store: AutoNextV2Store = (
            getattr(auto_next_v2_engine, "store", None) or AutoNextV2Store()
        )
        self._auto_next_v2_enabled = self._settings.get_bool(
            SETTING_AUTO_NEXT_V2, False
        )
        # Bumped whenever auto-next-v2 is toggled/reloaded, so a background
        # embedding already in flight can tell it must not store/start anew.
        self._auto_next_v2_generation = 0
        # Successful auto-next-v2 plays since the last reload/toggle; drives the
        # deterministic liked-track interleave (see AUTO_NEXT_V2_LIKE_EVERY).
        self._auto_next_v2_play_count = 0
        # Set by play_playlist/play_album: suppresses auto-next-v2 picks until that
        # playlist's remainder is exhausted (explicit order is kept in v1).
        self._playlist_context = False
        self._current_video_id = ""
        self._current_started_at: float | None = None
        self._outcome_token: tuple[str, float | None] | None = None
        self._recent_video_ids: list[str] = []
        # Cached auto-next-v2 ranking (picks + display tracks) shared by the
        # Up-Next panel and _next_auto_next_v2_track: recomputing cosine scores
        # over every embedding on each status heartbeat would hammer the
        # daemon loop, so it only recomputes when the inputs change
        # (new play, new feedback, new embedding, auto-next-v2 toggled).
        self._auto_next_v2_cache_version = 0
        self._auto_next_v2_cache: (
            tuple[Any, list[str], list[PlaylistTrack], set[str], dict[str, float]]
            | None
        ) = None
        # Cached current-track preference score, keyed by (version, video).
        self._current_score_cache: tuple[tuple[int, str], float | None] | None = None
        # Serialises auto-next-v2 pool warming so overlapping kicks collapse into
        # the one running pass (which re-reads the live queue each step).
        self._warm_lock = threading.Lock()
        # Serialises the background backfill worker (see
        # :meth:`_auto_next_v2_backfill_worker`): only one pass runs at a time.
        self._backfill_lock = threading.Lock()
        self.last_video_id: str = ""
        # Set when a play started from the Downloads list: auto-next then walks
        # this snapshot of the Downloads list instead of the queue/radio.
        self._downloads_context: list[DownloadedTrack] | None = None
        # Position in that snapshot of the last played download, so a manually
        # queued track can interrupt the walk and it resumes right after.
        self._downloads_pos: int | None = None
        # Tracks the user queued by hand (TUI ctrl+n, `queue add`). Inserted at
        # the front so the last added plays first, popped before the auto
        # queue; the watch-playlist refreshes never touch this list.
        self._next_queue: list[PlaylistTrack] = []
        # Bumped by :meth:`clear_queue` so an up-next fetch that was already
        # in flight when the queue was cleared cannot re-assign it.
        self._queue_generation = 0
        # Saved settings always win over the player's construction defaults.
        player = client.player
        player.volume = self._settings.get_int(SETTING_VOLUME, player.volume)
        player.muted = self._settings.get_bool(SETTING_MUTED)
        client.loop = self._settings.get_bool(SETTING_LOOP)
        self._auto_next = self._settings.get_bool(SETTING_AUTO_NEXT, True)
        if self._auto_next_v2_enabled:
            # Auto-next v2 is a replacement mode: classic auto-next is off
            # (and persisted off) while it is enabled, so toggling v2 off
            # later does not silently resurrect classic auto-advance.
            self.auto_next = False
            # Building the engine loads no weights (torch stays lazy); the
            # model itself loads on the first background embedding.
            self._ensure_auto_next_v2_engine()
            self._kick_auto_next_v2_backfill()

    @property
    def auto_next(self) -> bool:
        return self._auto_next

    @auto_next.setter
    def auto_next(self, value: bool) -> None:
        self._auto_next = value
        self._settings.set(SETTING_AUTO_NEXT, value)

    @property
    def auto_next_v2(self) -> bool:
        return self._auto_next_v2_enabled

    @auto_next_v2.setter
    def auto_next_v2(self, value: bool) -> None:
        self._auto_next_v2_enabled = value
        self._settings.set(SETTING_AUTO_NEXT_V2, value)

    @property
    def _should_auto_advance(self) -> bool:
        """Whether a natural track end should move on to the next track.

        Auto-next-v2 is a *replacement* auto-next mode, not an add-on that
        only reshapes manual skips: with it enabled, playback progresses on
        its own (reranking the queue, falling back to the classic queue
        order when no candidate is embedded yet) even if the classic
        auto-next switch is off — e.g. it was turned off earlier, or by
        ``queue clear``, and auto-next-v2 was enabled afterwards. Gating
        track-end solely on the classic switch left a v2-enabled session
        with a ranked queue sitting idle at the end of every track.
        ``queue clear`` turns both switches off, so its "nothing plays
        after the current track" guarantee still holds.
        """
        return self.auto_next or self._auto_next_v2_enabled

    @property
    def auto_next_v2_store(self) -> AutoNextV2Store:
        """The feedback/embedding store (also used while auto-next-v2 is off)."""
        return self._auto_next_v2_store

    def _ensure_auto_next_v2_engine(self) -> Any:
        """Return the auto-next-v2 engine, building the real one on first need."""
        if self._auto_next_v2_engine is None:
            from .auto_next_v2.engine import build_engine

            self._auto_next_v2_engine = build_engine(store=self._auto_next_v2_store)
        return self._auto_next_v2_engine

    def _auto_next_v2_ready(self) -> bool:
        """Enabled and the engine's model weights are present."""
        if not self._auto_next_v2_enabled:
            return False
        return bool(self._ensure_auto_next_v2_engine().is_ready())

    def _invalidate_auto_next_v2_queue(self) -> None:
        """Mark the cached auto-next-v2 ranking stale (inputs changed)."""
        self._auto_next_v2_cache_version += 1

    def _drop_auto_next_v2_engine(self) -> None:
        """Stop auto-next-v2 work now: cancel in-flight embedding starts and unload
        any loaded weights. The (cheap) engine object stays so a later
        re-enable/reload reuses the same store/embedder seam.

        The unload is non-blocking: quit/disable must never wait behind an
        in-flight embedding (ffmpeg decodes are terminated by the
        embedder; a running forward pass is abandoned to the idle eviction
        or process exit instead of stalling shutdown).
        """
        self._auto_next_v2_generation += 1
        self._invalidate_auto_next_v2_queue()
        engine = self._auto_next_v2_engine
        if engine is not None:
            unload = getattr(engine, "unload", None)
            if callable(unload):
                try:
                    unload(wait=False)
                except TypeError:
                    unload()

    def set_auto_next_v2(self, state: str) -> bool:
        """Turn auto-next-v2 on/off/toggle, persisting the setting.

        Turning it on requires the downloaded model; without it this raises
        :class:`PlayerError` pointing at ``auto-next-v2 enable``. Turning it off
        always works and takes effect immediately (no restart).
        """
        value = self._resolve_state(state, self._auto_next_v2_enabled)
        if value and not self._ensure_auto_next_v2_engine().is_ready():
            raise PlayerError(
                "auto-next-v2 model is not downloaded — run 'music-cli auto-next-v2 enable'"
            )
        self.auto_next_v2 = value
        if value:
            # Replacement mode: classic auto-next goes off (persisted), so
            # turning v2 off later leaves classic off too.
            self.auto_next = False
        self._auto_next_v2_play_count = 0
        self._invalidate_auto_next_v2_queue()
        if value:
            self._ensure_auto_next_v2_engine()
            self._kick_auto_next_v2_backfill()
            self._kick_auto_next_v2_warm()
        else:
            self._drop_auto_next_v2_engine()
        return value

    def reload_auto_next_v2(self) -> dict:
        """Re-read the auto-next-v2 setting and (un)load the engine to match.

        The daemon's ``auto_next_v2_reload`` answer: ``{enabled, model_ready,
        indexed, auto_next}``. Used after the CLI flips the setting directly.
        ``auto_next`` reports the classic switch (forced off while v2 is on)
        so the TUI can sync its badge. ``indexed`` counts embeddings stored
        under the engine's current ``model_id``.
        """
        self._auto_next_v2_enabled = self._settings.get_bool(
            SETTING_AUTO_NEXT_V2, False
        )
        self._auto_next_v2_generation += 1
        self._auto_next_v2_play_count = 0
        self._invalidate_auto_next_v2_queue()
        ready = False
        if self._auto_next_v2_enabled:
            self.auto_next = False
            ready = bool(self._ensure_auto_next_v2_engine().is_ready())
        else:
            self._drop_auto_next_v2_engine()
        engine = self._auto_next_v2_engine
        model_id = getattr(engine, "model_id", None) if engine is not None else None
        if model_id is None:
            from .auto_next_v2.model import MODEL_KEY

            model_id = MODEL_KEY
        indexed = self._auto_next_v2_store.embedding_count(model_id)
        if self._auto_next_v2_enabled:
            self._kick_auto_next_v2_backfill()
            self._kick_auto_next_v2_warm()
        return {
            "enabled": self._auto_next_v2_enabled,
            "model_ready": ready,
            "indexed": indexed,
            "auto_next": self.auto_next,
        }

    @property
    def settings(self) -> SettingsStore:
        """The shared settings store (the daemon also reads RPC settings)."""
        return self._settings

    def play_query(self, query: str) -> StreamInfo:
        """Play the first playable search result for ``query``.

        Results without a video id (artists, playlists) cannot be played
        directly and are skipped.
        """
        self._downloads_context = None
        self._playlist_context = False
        result = next((r for r in self.client.search(query) if r.video_id), None)
        if result is None:
            raise PlayerError(f"No playable results for {query!r}")
        stream = self.client.play_result(result)
        self._load_up_next(stream.video_id)
        self.record(stream)
        return stream

    def prepare_play(self, target: str, request: dict, progress=None) -> StreamInfo:
        """Network-only resolve+download for the daemon's async play path.

        Splits the slow network work (resolve, download into the cache) off the
        daemon's single event loop. Call on a worker thread; hand the result to
        :meth:`commit_play` on the main thread so AVFoundation playback starts
        where it can pump the run loop.

        A ``from_downloads`` request snapshots the Downloads list so playback
        stays inside it (see :meth:`play_video`); downloads are always cached,
        so this prepare returns instantly and there is no long gap where the
        up-next panel would show a stale context.
        """
        self._playlist_context = False
        self._downloads_context = (
            self.client.downloads.recent() if request.get("from_downloads") else None
        )
        if self._downloads_context is not None:
            # The downloads walk owns the up-next view; drop any stale
            # playlist remainder so it cannot sit hidden and be discarded
            # later without being counted.
            self.client.clear_queue()
        if target == "video_id":
            return self.client.prepare_playable(request["video_id"], progress=progress)
        if target == "query":
            result = next(
                (r for r in self.client.search(request["query"]) if r.video_id), None
            )
            if result is None:
                raise PlayerError(f"No playable results for {request['query']!r}")
            return self.client.prepare_playable(result.video_id, progress=progress)
        raise PlayerError(f"unsupported async play target: {target!r}")

    def commit_play(self, stream: StreamInfo) -> None:
        """Start playback of a prepared stream and apply session bookkeeping.

        Main thread only: start the AV player, refresh the up-next queue and
        record the play. Raises :class:`PlayerError` when playback doesn't start.
        """
        if not self.client.start_playable(stream):
            raise PlayerError(f"Playback did not start for {stream.video_id}")
        if self._downloads_context is None:
            self._load_up_next(stream.video_id)
        else:
            self._bookmark_download(stream.video_id)
        self.record(stream)

    def play_video(
        self,
        video_id: str,
        title: str = "",
        *,
        from_download: bool = False,
    ) -> StreamInfo:
        """Play ``video_id``; ``from_download`` keeps auto-next inside Downloads.

        Playing from the Downloads list snapshots the list order so each
        auto-advance (and manual next) stays in that list rather than falling
        into the queue/radio refill (see :meth:`next_track`). Any other play
        clears the context.
        """
        self._playlist_context = False
        self._downloads_context = (
            self.client.downloads.recent() if from_download else None
        )
        if from_download:
            # The downloads walk owns the up-next view; drop any stale
            # playlist remainder so it cannot sit hidden and be discarded
            # later without being counted.
            self.client.clear_queue()
        stream = self.client.play_video(video_id, title)
        if from_download:
            # The downloads walk is driven by the snapshot alone: a watch
            # playlist fetch here would be wasted network and its result is
            # never read while the context is active.
            self._bookmark_download(video_id)
        else:
            self._load_up_next(video_id)
        self.record(stream)
        return stream

    def play_download(self, video_id: str, title: str = "") -> StreamInfo:
        """Play a track from the Downloads list; auto-next stays in that list."""
        return self.play_video(video_id, title, from_download=True)

    def play_queue_track(self, index: int) -> StreamInfo:
        """Play the track shown at ``index`` in the Up-Next panel and record it.

        ``index`` addresses the merged view :meth:`queue` returns (what the
        TUI displays): manually queued tracks first, then the remaining
        downloads (inside the Downloads context), otherwise the auto-next-v2-ranked
        candidates followed by the rest of the YouTube queue in its original
        order. Outside Downloads/Downloads context the index is therefore
        resolved through that displayed list by video id, NOT mapped onto
        ``client.queue`` directly (auto-next-v2 ranking reorders it): a displayed
        track that is in ``client.queue`` plays via
        ``client.play_queue_track`` at its queue position to preserve the
        pop/re-insert-on-failure semantics, and any other displayed track
        (an injected liked track) plays by video id. Bounds are the
        displayed list's length. A failed play re-inserts the track where it
        was, like the client does for its own queue.
        """
        manual = len(self._next_queue)
        if self._downloads_context:
            up_next = self._downloads_up_next()
            if not 0 <= index < manual + len(up_next):
                raise PlayerError(f"No track at queue index {index}")
            if index < manual:
                return self._play_manual_at(index)
            target = up_next[index - manual]
            return self.play_download(target.video_id, target.title)
        displayed = self.queue()
        if not 0 <= index < len(displayed):
            raise PlayerError(f"No track at queue index {index}")
        if index < manual:
            return self._play_manual_at(index)
        self._downloads_context = None
        entry = displayed[index]
        video_id, title = entry["video_id"], entry["title"]
        queue_ids = [track.video_id for track in self.client.queue]
        if video_id in queue_ids:
            stream = self.client.play_queue_track(queue_ids.index(video_id))
        else:
            stream = self.client.play_video(video_id, title)
        self.record(stream)
        return stream

    def queue_add(
        self,
        *,
        video_id: str = "",
        title: str = "",
        query: str = "",
    ) -> dict:
        """Put a track at the front of the manual queue; last added plays first.

        Accepts a resolved ``video_id`` (``title`` is the display name and may
        be empty) or a ``query``, resolved through search like
        :meth:`play_query`. The manual queue outlives every watch-playlist
        refresh and plays before the auto queue. Returns the added track in
        the :meth:`queue` entry shape.
        """
        if bool(video_id) == bool(query):
            raise PlayerError("queue add needs a query or a video id, not both")
        artists: list[str] = []
        duration = ""
        if query:
            result = next((r for r in self.client.search(query) if r.video_id), None)
            if result is None:
                raise PlayerError(f"No playable results for {query!r}")
            video_id, title = result.video_id, result.title
            artists, duration = list(result.artists), result.duration
        track = PlaylistTrack(
            video_id=video_id,
            title=title,
            artists=artists,
            duration=duration,
        )
        self._next_queue.insert(0, track)
        return self._queue_entry(track)

    def _play_manual_at(self, index: int) -> StreamInfo:
        """Play and drop the manually queued track at ``index``.

        A track that refuses to play goes back where it was, so the manual
        queue stays intact — same failure handling as the client's queue.
        """
        return self._pop_manual(index)

    def _pop_manual(self, index: int) -> StreamInfo:
        track = self._next_queue.pop(index)
        try:
            stream = self.client.play_track(track)
        except PlayerError:
            self._next_queue.insert(index, track)
            raise
        self.record(stream)
        return stream

    def play_playlist(self, playlist_id: str, start_index: int = 0) -> StreamInfo:
        """Play a playlist from ``start_index``; the client queues the remainder."""
        self._downloads_context = None
        stream = self.client.play_from_playlist(playlist_id, start_index)
        self._playlist_context = True
        self.record(stream)
        return stream

    def playlist_track_removed(self, playlist_id: str, video_id: str) -> dict:
        """Drop ``video_id`` from the active playlist, if it is playing.

        Called after the user deletes a track from a playlist: the daemon's
        queue and loop snapshot are built from a fetch at play time, so
        without this they keep offering the deleted track forever.
        """
        removed = self.client.remove_from_playlist_queue(playlist_id, video_id)
        return {"updated": removed is not None, "queued_removed": removed or 0}

    def play_album(self, album_id: str, start_index: int = 0) -> StreamInfo:
        """Play an album from ``start_index``; the client queues the remainder."""
        self._downloads_context = None
        stream = self.client.play_album(album_id, start_index)
        self._playlist_context = True
        self.record(stream)
        return stream

    def stop(self) -> None:
        """Stop playback and drop the queue/current track.

        Keeps the daemon (and the history) alive; ``quit`` is the shutdown
        analogue.
        """
        self.client.player.stop()
        self.client.current = None
        self.client.queue = []
        self._next_queue = []
        self._playlist_context = False
        self._invalidate_auto_next_v2_queue()

    def resume_last(self) -> StreamInfo | None:
        """Replay the most recent history entry, if any."""
        track = self._history.most_recent()
        if track is None:
            return None
        return self.play_video(track.video_id, track.title)

    def record(self, stream: StreamInfo) -> None:
        """Persist one play into history and remember it for radio refills."""
        self._history.record(
            PlayedTrack(
                video_id=stream.video_id,
                title=stream.title,
                artists=tuple(stream.artists),
                duration=stream.duration,
            )
        )
        self.last_video_id = stream.video_id
        self._current_video_id = stream.video_id
        self._current_started_at = time.time()
        self._outcome_token = None
        if stream.video_id in self._recent_video_ids:
            self._recent_video_ids.remove(stream.video_id)
        self._recent_video_ids.append(stream.video_id)
        del self._recent_video_ids[:-RECENT_TRACK_LIMIT]
        self._invalidate_auto_next_v2_queue()
        self._kick_auto_next_v2_embed(stream.video_id)
        # No warm kick here: it fired before the async up-next fetch landed
        # and could warm the previous track's stale queue. Warming is kicked
        # from the up-next fetch's on_done, a radio refill, enable/reload,
        # and the end of the backfill worker instead.
        self._prefetch_next()

    # -- auto-next-v2 feedback + embedding ---------------------------------

    def _kick_auto_next_v2_embed(self, video_id: str) -> None:
        """Embed the just-played track in the background (auto-next-v2 on only)."""
        if not self._auto_next_v2_enabled:
            return
        generation = self._auto_next_v2_generation
        threading.Thread(
            target=self._embed_current,
            args=(video_id, generation),
            daemon=True,
            name="auto-next-v2-embed",
        ).start()

    def _embed_current(self, video_id: str, generation: int | None = None) -> None:
        """Background body: embed ``video_id`` from the audio cache if needed.

        Never raises and never runs inference on the caller's thread in
        production (the thread is spawned by :meth:`_kick_auto_next_v2_embed`).
        A disable/reload that bumped the generation stops both the start
        of a pass and the storing of its result: ``should_store`` is
        re-checked atomically inside ``store.upsert_embedding`` under its
        lock, so a cancelled pass cannot resurrect rows after a
        disable/purge/close.
        """
        try:
            if getattr(self, "_closed", False):
                return
            if generation is not None and generation != self._auto_next_v2_generation:
                return
            if not self._auto_next_v2_enabled:
                return
            engine = self._ensure_auto_next_v2_engine()
            if not engine.is_ready():
                return
            if getattr(self, "_closed", False):
                return
            if self._auto_next_v2_store.has_embedding(video_id, engine.model_id):
                return
            cache = getattr(self.client, "cache", None)
            path = cache.path_for(video_id) if cache is not None else None
            if path is None:
                return
            if generation is not None and generation != self._auto_next_v2_generation:
                return
            if getattr(self, "_closed", False):
                return
            # Re-check under the embedder's inference lock regime: a warming
            # pass may have embedded this track while we raced it here. (Worst
            # case a duplicate pass runs — inference is serialised by the
            # embedder lock and the upsert is idempotent.)
            if self._auto_next_v2_store.has_embedding(video_id, engine.model_id):
                return

            def should_store() -> bool:
                return (
                    not getattr(self, "_closed", False)
                    and self._auto_next_v2_enabled
                    and (
                        generation is None
                        or generation == self._auto_next_v2_generation
                    )
                )

            if engine.embed_track(video_id, path, should_store=should_store):
                self._invalidate_auto_next_v2_queue()
        except Exception:  # noqa: BLE001 — this thread must never raise
            return

    def _kick_auto_next_v2_warm(self) -> None:
        """Warm the auto-next-v2 candidate pool from the YouTube queue (background).

        Auto-next v2 reranks the current YouTube queue, so a queue track can
        only be reranked once it has an embedding. Whenever a fresh
        watch/radio queue arrives, its first few not-yet-embedded tracks
        (in queue order) are downloaded into the cache and embedded in the
        background — they then join the reranked pool directly. Bounded
        per pass, and a disable stops it between tracks.
        """
        if (
            getattr(self, "_closed", False)
            or not self._auto_next_v2_enabled
            or self._downloads_context
            or self._playlist_context
        ):
            return
        generation = self._auto_next_v2_generation
        threading.Thread(
            target=self._warm_auto_next_v2_pool,
            args=(generation,),
            daemon=True,
            name="auto-next-v2-warm",
        ).start()

    def _warm_auto_next_v2_pool(self, generation: int | None = None) -> None:
        """Background body: download + embed upcoming queue tracks.

        Re-reads the live client queue each step (a refresh may land
        mid-pass) and stops when the generation moves (disable/reload)
        or the per-pass limit is hit. Never raises.
        """
        if not self._warm_lock.acquire(blocking=False):
            return  # a pass is already running; it re-reads the live queue
        try:
            engine = self._ensure_auto_next_v2_engine()
            if not engine.is_ready():
                return
            attempted: set[str] = set()
            while len(attempted) < AUTO_NEXT_V2_WARM_LIMIT:
                if not self._auto_next_v2_enabled:
                    return
                if (
                    generation is not None
                    and generation != self._auto_next_v2_generation
                ):
                    return
                candidate = next(
                    (
                        track.video_id
                        for track in list(self.client.queue)
                        if track.video_id not in attempted
                        and not self._auto_next_v2_store.has_embedding(
                            track.video_id, engine.model_id
                        )
                    ),
                    None,
                )
                if candidate is None:
                    return
                attempted.add(candidate)
                cache = getattr(self.client, "cache", None)
                if cache is not None and cache.path_for(candidate) is None:
                    self.client.prefetch(candidate)
                self._embed_current(candidate, generation)
        finally:
            self._warm_lock.release()

    def _kick_auto_next_v2_backfill(self) -> None:
        """Start the background backfill of cached tracks (auto-next-v2 on + ready)."""
        if getattr(self, "_closed", False) or not self._auto_next_v2_enabled:
            return
        if not self._auto_next_v2_ready():
            return
        generation = self._auto_next_v2_generation
        threading.Thread(
            target=self._auto_next_v2_backfill_worker,
            args=(generation,),
            daemon=True,
            name="auto-next-v2-backfill",
        ).start()

    def _auto_next_v2_backfill_worker(self, generation: int | None = None) -> None:
        """Background body: embed every cached track that has no embedding yet.

        Runs in the daemon (never the CLI) so enabling v2 never blocks on
        indexing. Re-checks ``should_continue`` between tracks — a
        disable/reload/close stops the pass and the store predicate stops
        a track whose inference was cancelled mid-flight. Never raises.
        """
        try:
            if generation is None:
                generation = self._auto_next_v2_generation

            def should_continue() -> bool:
                return (
                    not getattr(self, "_closed", False)
                    and self._auto_next_v2_enabled
                    and generation == self._auto_next_v2_generation
                )

            if not should_continue():
                return
            if not self._backfill_lock.acquire(blocking=False):
                return  # a backfill pass is already running
            try:
                if not should_continue():
                    return
                engine = self._ensure_auto_next_v2_engine()
                if not should_continue() or not engine.is_ready():
                    return
                cache = getattr(self.client, "cache", None)
                if cache is not None and hasattr(cache, "iter_cached"):
                    try:
                        self._auto_next_v2_store.prune_implicit_feedback(
                            time.time() - 180 * 24 * 3600
                        )
                    except Exception as exc:  # noqa: BLE001 — retention is best-effort
                        logger.warning(
                            "auto-next-v2 implicit-feedback prune failed: %s", exc
                        )

                    def on_progress(done: int, total: int, video_id: str) -> None:
                        # Newly indexed rows must be visible to this session's
                        # own cached ranking immediately.
                        self._invalidate_auto_next_v2_queue()

                    def on_error(video_id: str, exc: Exception) -> None:
                        logger.warning(
                            "auto-next-v2 backfill failed for %s: %s", video_id, exc
                        )

                    from .auto_next_v2.engine import backfill_embeddings

                    backfill_embeddings(
                        cache.iter_cached(),
                        self._auto_next_v2_store,
                        engine.embedder,
                        is_enabled=should_continue,
                        on_progress=on_progress,
                        on_error=on_error,
                    )
            finally:
                self._backfill_lock.release()
            if should_continue():
                self._kick_auto_next_v2_warm()
        except Exception:  # this thread must never raise
            logger.warning("auto-next-v2 backfill failed", exc_info=True)
            return

    def set_feedback(self, video_id: str, kind: str) -> dict:
        """Record explicit feedback for a track (``video_id`` defaults to the
        currently playing track).

        ``like``/``dislike``/``clear`` rate the track itself; pressing the
        same rating again clears it, exactly like the TUI/CLI keys.
        ``rec_good``/``rec_bad`` instead rate the *recommendation*: they
        steer the auto-next-v2 ranker (as a weak positive/negative
        exemplar) without changing the track's like/dislike state. All of
        it is recorded even while auto-next-v2 is off — it seeds the
        preference vector for when it is enabled. Returns ``{video_id,
        rating, auto_next_v2_enabled}`` plus ``recommendation`` for the
        recommendation marks, where ``rating`` is the resulting latest
        track rating.
        """
        if kind not in ("like", "dislike", "clear", "rec_good", "rec_bad"):
            raise PlayerError(f"unknown feedback kind: {kind!r}")
        target = video_id or self._current_video_id or self.last_video_id
        if not target:
            raise PlayerError("nothing is playing — cannot rate a track")
        if kind in ("rec_good", "rec_bad"):
            self._auto_next_v2_store.record_feedback(target, kind)
            self._invalidate_auto_next_v2_queue()
            return {
                "video_id": target,
                "rating": self._auto_next_v2_store.latest_rating(target),
                "recommendation": kind,
                "auto_next_v2_enabled": self._auto_next_v2_enabled,
            }
        current_rating = self._auto_next_v2_store.latest_rating(target)
        if kind == "clear" or kind == current_rating:
            self._auto_next_v2_store.record_feedback(target, "clear")
            rating: str | None = None
        else:
            self._auto_next_v2_store.record_feedback(target, kind)
            rating = kind
        self._invalidate_auto_next_v2_queue()
        return {
            "video_id": target,
            "rating": rating,
            "auto_next_v2_enabled": self._auto_next_v2_enabled,
        }

    def _log_listening_outcome(self, reason: str) -> None:
        """Record how the outgoing track was listened to (once per play).

        Natural end logs ``complete``; a manual next logs ``skip`` only for
        an early exit (<30 s and <25%), or ``complete`` when ≥90% was
        listened; anything in between logs nothing.
        """
        video_id = self._current_video_id or self.last_video_id
        if not video_id:
            return
        token = (video_id, self._current_started_at)
        if self._outcome_token == token:
            return
        self._outcome_token = token
        if not self._auto_next_v2_enabled:
            # While v2 is off, implicit outcomes cost nothing and are not
            # logged (explicit set_feedback still records, see there).
            return
        player = self.client.player
        listened = float(getattr(player, "position", 0.0) or 0.0)
        duration = _duration_seconds(getattr(player, "duration", None))
        current = self.client.current
        if duration is None and current is not None:
            duration = _duration_seconds(getattr(current, "duration", None))
        fraction = listened / duration if duration else None
        kind: str | None = None
        if reason == "natural":
            kind = "complete"
        elif reason == "manual":
            if listened < SKIP_MAX_SECONDS and (
                fraction is None or fraction < SKIP_MAX_FRACTION
            ):
                kind = "skip"
            elif fraction is not None and fraction >= COMPLETE_MIN_FRACTION:
                kind = "complete"
        if kind is not None:
            self._auto_next_v2_store.record_feedback(
                video_id,
                kind,
                listened_seconds=listened,
                duration=duration,
            )
            self._invalidate_auto_next_v2_queue()

    def remove_download(self, video_id: str) -> None:
        """Delete one offline download (audio file and its index entry)."""
        self.client.remove_download(video_id)

    def _prefetch_next(self) -> None:
        """Download the next up-next track ahead of auto-advance, if used.

        Only the immediate N+1 track is fetched, never the whole queue, and
        only while auto-advance is on (classic auto-next or auto-next-v2).
        When the auto-next-v2 gate is open and auto-next-v2
        picks exist that is the auto-next-v2 top pick (what will actually play),
        not blindly ``queue[0]``; otherwise ``queue[0]`` as before. Runs in
        a background thread so the download never blocks playback.
        Best-effort: :meth:`client.prefetch` swallows failures.
        """
        # Loop mode replays the current track on end; it never advances to
        # the next track, so a speculative download there would be wasted.
        if not self._should_auto_advance or self.client.loop:
            return
        if self._next_queue:
            target = self._next_queue[0].video_id
        elif self._downloads_context:
            # Inside Downloads every candidate is already cached locally.
            return
        else:
            target = ""
            if self._auto_next_v2_gate_open():
                auto_next_v2_picks = self._auto_next_v2_picks()
                if auto_next_v2_picks:
                    target = auto_next_v2_picks[0]
            if not target and self.client.queue:
                target = self.client.queue[0].video_id
            if not target:
                return
        threading.Thread(
            target=self.client.prefetch, args=(target,), daemon=True, name="prefetch"
        ).start()

    def _load_up_next(self, video_id: str) -> None:
        """Refresh the up-next queue off the daemon thread.

        ``load_queue`` is a slow network call; running it inline on the daemon's
        single event loop would stall every other request (a cached play, status,
        next) behind it for the whole fetch. Spawn it instead, exactly like
        :meth:`_prefetch_next`; a fetch failure just leaves the queue empty.

        The fetch carries the queue generation it started under, so a clear that
        lands mid-fetch makes the result stale and it is discarded.
        """
        generation = self._queue_generation

        def is_stale() -> bool:
            return self._queue_generation != generation

        threading.Thread(
            target=_load_up_next_safe,
            args=(self.client, video_id, is_stale, self._kick_auto_next_v2_warm),
            daemon=True,
            name="up-next",
        ).start()

    def on_track_end(self) -> None:
        self._log_listening_outcome("natural")
        self.client.current = None
        if self._should_auto_advance:
            self.next_track(reason="natural")

    def next_track(self, reason: str = "manual") -> PlaylistTrack | None:
        """Play the next track, refilling the queue when it runs dry.

        A manually queued track (see :meth:`queue_add`) always plays first;
        it may interrupt a Downloads walk, which then resumes where it left
        off. Playing from the Downloads list wraps to the first track at the
        end, so the list plays continuously like a normal playlist. When
        auto-next-v2 is on (and no explicit playlist is mid-play), the auto-next-v2
        pick reranks the current YouTube queue (plus liked tracks) and
        replaces the watch-queue pop, the playlist-loop refill and the
        radio refill below; with auto-next-v2 off — or no embedded candidate —
        exactly those classic fallbacks run, in their classic order.

        ``reason="manual"`` (the daemon's ``next`` command, the default)
        logs a listening outcome for the outgoing track; ``"natural"``
        comes from :meth:`on_track_end`, which already logged ``complete``.
        Returns ``None`` when there is nothing to play anywhere;
        stream-resolution errors propagate.
        """
        self._log_listening_outcome(reason)
        client = self.client
        if self._next_queue:
            return self._pop_manual(0)
        if self._downloads_context:
            return self._next_download()
        # Remember whether any candidate was even attempted: a refill retry
        # (below) must not re-attempt picks whose playback just failed.
        had_v2_picks = bool(self._auto_next_v2_picks())
        v2_pick = self._next_auto_next_v2_track()
        if v2_pick is not None:
            return v2_pick
        if not client.queue:
            client.loop_playlist()
        if not client.queue and self.last_video_id:
            try:
                client.load_queue(self.last_video_id, radio=True)
            except PlayerError:
                pass
            else:
                self._kick_auto_next_v2_warm()  # embed the fresh radio tracks for later
        if not client.queue:
            return None
        if not had_v2_picks:
            # The queue ran dry and was just refilled: rerank the fresh
            # queue before popping it classically. Refills often contain
            # already-embedded tracks (embeddings outlive cache eviction),
            # and for an explicit playlist the gate stays closed, so the
            # playlist order is still kept. Skipped when the first attempt
            # already had (and failed) picks, so failing tracks are not
            # retried within the same advance.
            v2_pick = self._next_auto_next_v2_track()
            if v2_pick is not None:
                return v2_pick
        track = client.next()
        self.record(self.client.current)  # type: ignore[arg-type]
        return track

    def _auto_next_v2_gate_open(self) -> bool:
        """Whether auto-next-v2 currently decides what plays next.

        Auto-next v2 on, engine ready, and — for an explicit playlist/album play
        — its queued remainder exhausted. The Up-Next panel and
        :meth:`_next_auto_next_v2_track` share this gate so the panel always
        shows what will actually play.
        """
        if not self._auto_next_v2_enabled:
            return False
        if self._playlist_context and self.client.queue:
            return False
        return bool(self._ensure_auto_next_v2_engine().is_ready())

    def _auto_next_v2_candidate_ids(
        self, embeddings: dict, current_id: str, ratings=None
    ) -> list[str]:
        """The auto-next-v2 candidate pool: embedded tracks from the CURRENT
        YouTube queue, plus embedded liked tracks (latest rating ==
        ``"like"``, not current) injected alongside them, restricted to the
        current track's embedding-space genre neighbourhood.

        This is the core redesign: auto-next-v2 reranks what YouTube already
        queued (plus the user's own likes) instead of picking from every
        locally indexed track ever accumulated in the store. Queue tracks
        without an embedding yet are not candidates — warming embeds them
        in the background and they join the pool on later passes; until
        then auto-next-v2 yields nothing (or only liked tracks) and the classic
        queue order plays. Recently played tracks (the last
        :data:`RECENT_TRACK_LIMIT`) are excluded entirely, so a liked track
        cannot be replayed immediately by the interleave. Both queue
        candidates and liked-track injection are genre-gated: an unrelated
        track never enters the pool (when the current track has no
        embedding, :func:`same_genre_ids` returns the pool ungated).
        """
        # Recently played tracks (the last RECENT_TRACK_LIMIT, current
        # included) are never candidates — in particular a just-played
        # liked track must not be replayed by the liked interleave or by
        # its own outsized share of the preference vector.
        recent = set(self._recent_video_ids)
        candidates: list[str] = []
        seen: set[str] = set()
        for track in self.client.queue:
            video_id = track.video_id
            if (
                video_id in embeddings
                and video_id not in seen
                and video_id not in recent
            ):
                seen.add(video_id)
                candidates.append(video_id)
        ratings_map = (
            ratings
            if ratings is not None
            else self._auto_next_v2_store.latest_ratings()
        )
        for video_id, rating in ratings_map.items():
            if (
                rating == "like"
                and video_id != current_id
                and video_id in embeddings
                and video_id not in seen
                and video_id not in recent
            ):
                seen.add(video_id)
                candidates.append(video_id)
        return same_genre_ids(embeddings, current_id, candidates)

    @staticmethod
    def _normalised_artists(artists) -> set[str]:
        return {name.strip().lower() for name in artists if name and name.strip()}

    def _recent_artists(self) -> set[str]:
        """Artists of the recently played tracks (one history read)."""
        artists: set[str] = set()
        for played in self._history.recent(RECENT_TRACK_LIMIT):
            artists.update(self._normalised_artists(played.artists))
        return artists

    def _candidate_artists(self, video_id: str) -> set[str]:
        """A candidate's artists: the queue entry's own metadata when it is
        queued, else the best known metadata (cache/history) for a liked
        track."""
        for track in self.client.queue:
            if track.video_id == video_id:
                return self._normalised_artists(track.artists)
        _title, artists, _duration = self._track_meta(video_id)
        return self._normalised_artists(artists)

    def _auto_next_v2_picks(self) -> list[str]:
        """Ranked auto-next-v2 candidates, best first (cached until inputs change).

        Candidates are restricted (see :meth:`_auto_next_v2_candidate_ids`) to the
        current YouTube queue plus liked tracks; raw Rocchio scores come
        from :func:`scored_auto_next_v2_picks` over the full embedding store (the
        preference vector still needs every exemplar), then the session
        subtracts :data:`SAME_ARTIST_PENALTY` for candidates sharing an
        artist with a recently played track, re-sorts, and MMR-diversifies
        the top window. On every :data:`AUTO_NEXT_V2_LIKE_EVERY`th auto-next-v2 play the
        liked subsequence (in ranked order) is tried first.
        """
        if not self._auto_next_v2_gate_open():
            return []
        current = self.client.current
        current_id = (
            current.video_id
            if current is not None
            else (self._current_video_id or self.last_video_id)
        )
        # The cache key also carries the live queue signature, the current
        # track, and the interleave counter: a queue that lands (or changes)
        # after a prefetch computed picks must not be stuck with them, and
        # liked-first ordering flips with the counter. Embedding/feedback
        # arrivals still invalidate via the version bump.
        cache_key = (
            self._auto_next_v2_cache_version,
            tuple(track.video_id for track in self.client.queue),
            current_id,
            self._auto_next_v2_play_count % AUTO_NEXT_V2_LIKE_EVERY,
        )
        if (
            self._auto_next_v2_cache is not None
            and self._auto_next_v2_cache[0] == cache_key
        ):
            return self._auto_next_v2_cache[1]
        engine = self._ensure_auto_next_v2_engine()
        embeddings = self._auto_next_v2_store.all_embeddings(engine.model_id)
        picks: list[str] = []
        excluded: set[str] = set()
        scores: dict[str, float] = {}
        if len(embeddings) >= 2:
            # Load the feedback log once per recompute: the ratings drive
            # candidate injection and the liked-first reorder, and the same
            # events drive scoring.
            events = self._auto_next_v2_store.feedback_events()
            ratings = latest_ratings(events)
            candidate_ids = self._auto_next_v2_candidate_ids(
                embeddings, current_id, ratings=ratings
            )
            if candidate_ids:
                scored = scored_auto_next_v2_picks(
                    embeddings,
                    events,
                    current_video_id=current_id,
                    candidate_ids=candidate_ids,
                    recent_video_ids=self._recent_video_ids,
                )
                recent_artists = self._recent_artists()
                if recent_artists and scored:
                    scored = [
                        (
                            video_id,
                            score
                            - (
                                SAME_ARTIST_PENALTY
                                if self._candidate_artists(video_id) & recent_artists
                                else 0.0
                            ),
                        )
                        for video_id, score in scored
                    ]
                    scored.sort(key=lambda item: (-item[1], item[0]))
                scores = dict(scored)
                picks = [
                    video_id
                    for video_id, _score in diversify_scored(embeddings, scored)
                ]
                if self._auto_next_v2_play_count % AUTO_NEXT_V2_LIKE_EVERY == (
                    AUTO_NEXT_V2_LIKE_EVERY - 1
                ):
                    liked_ids = {
                        vid for vid, rating in ratings.items() if rating == "like"
                    }
                    picks = [vid for vid in picks if vid in liked_ids] + [
                        vid for vid in picks if vid not in liked_ids
                    ]
                # Cap the playable picks to what the panel displays, so the
                # panel and _next_auto_next_v2_track agree and entries past
                # the limit cannot be playable yet invisible.
                picks = picks[:AUTO_NEXT_V2_QUEUE_DISPLAY_LIMIT]
                # Embedded candidates auto-next-v2 filtered out (dislikes etc.) must
                # not reappear in the panel's unembedded "rest" section.
                excluded = set(candidate_ids) - set(picks)
        tracks = []
        for video_id in picks:
            # Prefer the queue entry's own metadata when queued (titles and
            # artists are already at hand); liked tracks use cache/history.
            queued = next(
                (track for track in self.client.queue if track.video_id == video_id),
                None,
            )
            if queued is not None:
                tracks.append(queued)
                continue
            title, artists, duration = self._track_meta(video_id)
            tracks.append(
                PlaylistTrack(
                    video_id=video_id,
                    title=title,
                    artists=artists,
                    duration=duration,
                )
            )
        self._auto_next_v2_cache = (cache_key, picks, tracks, excluded, scores)
        return picks

    def _auto_next_v2_queue_tracks(self) -> list[PlaylistTrack]:
        """The auto-next-v2-ranked Up-Next entries, or ``[]`` when auto-next-v2 gives
        nothing (gate closed or no surviving candidate)."""
        if not self._auto_next_v2_picks() or self._auto_next_v2_cache is None:
            return []
        return list(self._auto_next_v2_cache[2])

    def _next_auto_next_v2_track(self) -> PlaylistTrack | None:
        """Play the best auto-next-v2 candidate, or ``None`` to use the fallbacks.

        Candidates whose playback fails are skipped in favour of the
        next-ranked one (on a liked-first play, failing liked tracks fall
        through to the normal order). A successful queue candidate is
        removed from ``client.queue`` so it cannot be offered again; a
        liked candidate outside the queue leaves the queue untouched. Only
        successful plays advance the liked-interleave counter.
        """
        for video_id in self._auto_next_v2_picks():
            title, artists, duration = self._track_meta(video_id)
            try:
                stream = self.client.play_video(video_id, title)
            except PlayerError:
                continue
            # Deliberately keep _playlist_context: an explicit playlist/album
            # context survives a v2/liked play once its queue ran dry, so the
            # subsequent loop refill stays in playlist order until an explicit
            # non-playlist play resets the context.
            self._auto_next_v2_play_count += 1
            for position, queued in enumerate(self.client.queue):
                if queued.video_id == video_id:
                    del self.client.queue[position]
                    break
            self.record(stream)
            return PlaylistTrack(
                video_id=video_id,
                title=stream.title or title,
                artists=list(stream.artists) or artists,
                duration=_duration_seconds(getattr(stream, "duration", None))
                or duration,
            )
        return None

    def _track_meta(self, video_id: str) -> tuple[str, list[str], float | None]:
        """Best known metadata for a auto-next-v2 candidate.

        The live YouTube queue entry wins (fresh API metadata), then the
        cache, then history. Cache/history rows whose title is the video
        id itself are placeholders (adopted orphan cache files) and count
        as missing — displaying them would show the id/link as the name.
        """
        for track in self.client.queue:
            if track.video_id == video_id and track.title and track.title != video_id:
                return (
                    track.title,
                    list(track.artists),
                    _duration_seconds(track.duration),
                )
        cache = getattr(self.client, "cache", None)
        if cache is not None:
            cached = cache.lookup(video_id)
            if cached is not None and cached.title and cached.title != video_id:
                return (
                    cached.title,
                    list(cached.artists),
                    _duration_seconds(cached.duration),
                )
        for played in self._history.recent(500):
            if played.video_id == video_id and played.title != video_id:
                return (
                    played.title,
                    list(played.artists),
                    _duration_seconds(played.duration),
                )
        return video_id, [], None

    def _next_download(self) -> PlaylistTrack | None:
        """Play the next track in the Downloads snapshot, wrapping to the first
        at the end so the list plays continuously (like a normal playlist).

        Walks from ``_downloads_pos``, the snapshot index of the last played
        download, so a manually queued track (never a member of the snapshot)
        can interrupt the walk without losing the position. Without a
        bookmark, locate the currently playing track; on natural track end
        :meth:`on_track_end` clears ``client.current`` before this runs, so
        fall back to ``last_video_id``.
        """
        tracks = self._downloads_context or ()
        if not tracks:
            self._downloads_context = None
            return None
        if self._downloads_pos is None:
            current = self.client.current
            current_vid = (
                current.video_id if current is not None else self.last_video_id
            )
            self._downloads_pos = next(
                (i for i, track in enumerate(tracks) if track.video_id == current_vid),
                None,
            )
        if self._downloads_pos is None:
            # No bookmark and the current track isn't in the snapshot; stop.
            self._downloads_context = None
            return None
        nxt = tracks[(self._downloads_pos + 1) % len(tracks)]
        return self.play_video(nxt.video_id, nxt.title, from_download=True)

    def _bookmark_download(self, video_id: str) -> None:
        """Remember where the Downloads walk is, so it can resume after a
        manually queued track interrupts it."""
        self._downloads_pos = None
        for i, track in enumerate(self._downloads_context or ()):
            if track.video_id == video_id:
                self._downloads_pos = i
                return

    def pause(self) -> None:
        self.client.player.pause()

    def resume(self) -> None:
        self.client.player.resume()

    def toggle(self) -> None:
        if self.client.current is None:
            # Nothing loaded: resume the last history track, same as `resume`.
            if self.resume_last() is None:
                return  # nothing to play; stays idle
            return
        self.client.player.toggle()

    def seek(
        self, *, offset: float | None = None, position: float | None = None
    ) -> None:
        """Seek absolutely or relatively; a no-op with nothing loaded."""
        if self.client.current is None:
            return
        if position is not None:
            self.client.player.seek(position)
        elif offset is not None:
            self.client.player.seek_relative(offset)

    def set_volume(self, *, volume: int | None = None, delta: int | None = None) -> int:
        """Set or bump the volume (the player clamps to 0-100); persists."""
        player = self.client.player
        if volume is not None:
            player.volume = volume
        elif delta is not None:
            player.volume = player.volume + delta
        self._settings.set(SETTING_VOLUME, player.volume)
        return player.volume

    def set_muted(self, state: str) -> bool:
        value = self._resolve_state(state, self.client.player.muted)
        self.client.player.muted = value
        self._settings.set(SETTING_MUTED, value)
        return value

    def set_loop(self, state: str) -> bool:
        value = self._resolve_state(state, self.client.loop)
        self.client.loop = value
        self._settings.set(SETTING_LOOP, value)
        return value

    def set_auto_next(self, state: str) -> bool:
        value = self._resolve_state(state, self.auto_next)
        self.auto_next = value
        return value

    @staticmethod
    def _resolve_state(state: str, current: bool) -> bool:
        """Map an on/off/toggle word onto a new boolean value."""
        if state not in _ON_OFF:
            raise ValueError(
                f"Invalid state {state!r}: expected 'on', 'off' or 'toggle'"
            )
        return not current if state == "toggle" else state == "on"

    def _auto_next_v2_current_score(self, current_id: str) -> float | None:
        """Cosine of the current track to the preference vector (display).

        ``None`` when auto-next-v2 is off/not ready, the track has no
        embedding, or there is no feedback-derived preference vector yet
        (the no-feedback fallback would trivially score the track 1.0).
        Cached per (cache version, track) — recomputing the Rocchio sums
        on every status heartbeat would hammer the daemon loop.
        """
        if not current_id or not self._auto_next_v2_ready():
            return None
        key = (self._auto_next_v2_cache_version, current_id)
        if self._current_score_cache is not None and (
            self._current_score_cache[0] == key
        ):
            return self._current_score_cache[1]
        score: float | None = None
        engine = self._ensure_auto_next_v2_engine()
        embeddings = self._auto_next_v2_store.all_embeddings(engine.model_id)
        current_emb = embeddings.get(current_id)
        if current_emb:
            query = preference_vector(
                embeddings, self._auto_next_v2_store.feedback_events()
            )
            if query is not None:
                score = cosine(current_emb, query)
        self._current_score_cache = (key, score)
        return score

    def status(self) -> dict:
        """A JSON-serializable snapshot for IPC clients."""
        # Lazy idle eviction: the status heartbeat is the one periodic
        # touchpoint the daemon already has, so a model idle past the TTL
        # releases its RAM here instead of needing a watcher thread. The
        # check is a timestamp comparison when unloaded or recently used.
        engine = self._auto_next_v2_engine
        if engine is not None:
            unload_if_idle = getattr(engine, "unload_if_idle", None)
            if callable(unload_if_idle):
                unload_if_idle()
        player = self.client.player
        current = self.client.current
        return {
            "state": "stopped"
            if current is None
            else "paused"
            if player.paused
            else "playing",
            "track": {
                "video_id": current.video_id,
                "title": current.title,
                "artists": list(current.artists),
                "duration": current.duration,
                "auto_next_v2_score": (
                    round(score, 4)
                    if (score := self._auto_next_v2_current_score(current.video_id))
                    is not None
                    else None
                ),
            }
            if current is not None
            else None,
            "position": player.position,
            "duration": player.duration,
            "volume": player.volume,
            "muted": player.muted,
            "loop": self.client.loop,
            "auto_next": self.auto_next,
            "auto_next_v2": self._auto_next_v2_enabled,
            "auto_next_v2_ready": self._auto_next_v2_ready(),
            "rating": (
                self._auto_next_v2_store.latest_rating(current.video_id)
                if current is not None
                else None
            ),
            "queue": self.queue(),
        }

    def clear_queue(self) -> int:
        """Drop every queued track and turn auto-next off.

        Clears the manual queue, the auto queue (and its playlist loop
        snapshot), and any active Downloads walk, then disables auto-next so
        nothing plays after the current track. Both auto-advance switches are
        turned off — classic auto-next and auto-next-v2 (which also
        auto-advances, see :attr:`_should_auto_advance`) — otherwise a
        v2-enabled session would rerank/refill and play something anyway.
        The settings are persisted, so they stay off across restarts until
        the user turns them back on. Returns the number of tracks dropped.
        """
        dropped = len(self.queue())
        self._queue_generation += 1
        self.set_auto_next("off")
        if self._auto_next_v2_enabled:
            self.set_auto_next_v2("off")
        self.client.clear_queue()
        self._next_queue = []
        self._downloads_context = None
        self._downloads_pos = None
        self._playlist_context = False
        return dropped

    def queue(self) -> list[dict]:
        """The Up-Next view: manual queue first, then what actually plays next.

        Inside Downloads that is the Downloads remainder; while auto-next-v2
        is active (and not suppressed by an explicit playlist) it is the
        auto-next-v2-ranked candidates (embedded queue tracks plus injected liked
        tracks) followed by the not-yet-embedded YouTube queue in its
        original order — the same ranking :meth:`_next_auto_next_v2_track` plays
        from; otherwise the client's auto (watch/playlist) queue.
        """
        scores: dict[str, float] = {}
        if self._downloads_context:
            source: list[PlaylistTrack | DownloadedTrack] = [
                *self._next_queue,
                *self._downloads_up_next(),
            ]
        else:
            v2_queue = self._auto_next_v2_queue_tracks()
            if v2_queue:
                # Ranked (embedded) candidates first — those are what
                # auto-advance will play — then the not-yet-embedded
                # YouTube queue tracks in their original order. As
                # background warming embeds them, they move up into the
                # ranked section.
                ranked_ids = set(self._auto_next_v2_picks())
                excluded = (
                    self._auto_next_v2_cache[3]
                    if self._auto_next_v2_cache is not None
                    else set()
                )
                rest = [
                    track
                    for track in self.client.queue
                    if track.video_id not in ranked_ids
                    and track.video_id not in excluded
                ]
                source = [*self._next_queue, *v2_queue, *rest]
                scores = (
                    self._auto_next_v2_cache[4]
                    if self._auto_next_v2_cache is not None
                    and len(self._auto_next_v2_cache) > 4
                    else {}
                )
            else:
                source = [*self._next_queue, *self.client.queue]
                scores = {}
        return [
            self._queue_entry(track, scores.get(track.video_id)) for track in source
        ]

    def _downloads_up_next(self) -> list[DownloadedTrack]:
        """The remaining tracks of the active Downloads list.

        Mirrors the order :meth:`_next_download` walks (from the bookmark, or
        the currently playing track before the first bookmark), so the
        Up-Next panel shows exactly what auto-advance will play.
        """
        tracks = list(self._downloads_context or ())
        pos = self._downloads_pos
        if pos is None:
            current = self.client.current
            if current is not None:
                pos = next(
                    (
                        i
                        for i, track in enumerate(tracks)
                        if track.video_id == current.video_id
                    ),
                    None,
                )
        if pos is not None:
            return tracks[pos + 1 :]
        return tracks

    @staticmethod
    def _queue_entry(
        track: PlaylistTrack | DownloadedTrack, score: float | None = None
    ) -> dict:
        return {
            "video_id": track.video_id,
            "title": track.title,
            "artists": list(track.artists),
            "duration": track.duration,
            # Final auto-next-v2 ranking score for ranked candidates;
            # None for manual/downloads/unembedded entries.
            "score": round(score, 4) if isinstance(score, (int, float)) else None,
        }

    def close(self) -> None:
        self._closed = True
        self._auto_next_v2_generation += 1
        self._drop_auto_next_v2_engine()
        self.client.close()
        self._history.close()
        self._settings.close()
        self._auto_next_v2_store.close()
