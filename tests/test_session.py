from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

from music_cli.client import MusicClient
from music_cli.core.errors import PlayerError
from music_cli.session import PlaybackSession
from music_cli.storage.cache import AudioCache
from music_cli.storage.state import (
    SETTING_AUTO_NEXT,
    SETTING_LOOP,
    SETTING_MUTED,
    SETTING_VOLUME,
    PlayedTrack,
    PlayHistoryStore,
    SettingsStore,
)
from music_cli.yt.extract import PlaylistTrack, StreamExtractor, StreamInfo
from music_cli.yt.search import SearchResult


def make_result(video_id="abc", title="Some Song", artists=("Some Artist",)):
    return SearchResult(
        result_type="song" if video_id else "artist",
        title=title,
        artists=list(artists),
        album="An Album",
        duration="3:21",
        video_id=video_id,
        browse_id="",
        year="2024",
        raw={},
    )


def make_track(video_id="t1", title="Track One", artists=("Artist A",)):
    return PlaylistTrack(video_id=video_id, title=title, artists=list(artists))


class _NoThread:
    """Thread stand-in that records its target instead of running it."""

    def __init__(self, target, args=(), daemon=None, name=None):
        self.target = target
        self.args = args

    def start(self):
        pass


def _no_threads(monkeypatch) -> list[_NoThread]:
    """Patch session threads to record-only; returns the created stand-ins."""
    created: list[_NoThread] = []

    def factory(target, args=(), daemon=None, name=None):
        thread = _NoThread(target, args)
        created.append(thread)
        return thread

    monkeypatch.setattr("music_cli.session.threading.Thread", factory)
    return created


class FakeExtractor:
    def __init__(self):
        self.resolved = []

    def resolve(self, video_id):
        self.resolved.append(video_id)
        return StreamInfo(
            video_id=video_id, title=f"Stream {video_id}", stream_url="https://u"
        )

    def download(self, video_id, target, progress_hook=None):
        path = Path(f"{target}.m4a")
        path.write_bytes(b"audio")
        return str(path)


class FakePlayer:
    def __init__(self):
        self.played = []
        self._volume = 80
        self.muted = False
        self.loop = False
        self.position = 0.0
        self.duration = None
        self.playing = False
        self.paused = True
        self.seek_calls = []

    @property
    def volume(self):
        return self._volume

    @volume.setter
    def volume(self, value):
        self._volume = max(0, min(100, value))

    def play(self, stream):
        self.played.append(stream)
        self.position = 0.5
        self.duration = 200.0
        self.playing = True
        self.paused = False

    def pause(self):
        self.paused = True
        self.playing = False

    def resume(self):
        self.paused = False
        self.playing = True

    def toggle(self):
        self.pause() if not self.paused else self.resume()

    def seek(self, seconds):
        self.seek_calls.append(("seek", seconds))
        self.position = seconds

    def seek_relative(self, delta):
        self.seek_calls.append(("relative", delta))
        self.position += delta

    def pump(self):
        pass

    def stop(self):
        self.paused = True
        self.playing = False
        self.position = 0.0
        self.duration = None

    def close(self):
        pass


class FakeWatch:
    """Serves up-next tracks; can fail or only answer radio requests."""

    def __init__(self, tracks=(), radio_tracks=None, error=None):
        self._tracks = list(tracks)
        self._radio_tracks = radio_tracks
        self._error = error
        self.calls = []

    def get(
        self, video_id=None, playlist_id=None, radio=False, shuffle=False, limit=None
    ):
        self.calls.append((video_id, radio))
        if self._error is not None:
            raise self._error
        if radio and self._radio_tracks is not None:
            return self._radio_tracks
        return self._tracks


class FakeSearch:
    def __init__(self, results):
        self._results = results

    def search(self, query, limit=20, filter=None):
        return self._results


class FakeLibrary:
    def __init__(self, tracks=()):
        self._tracks = list(tracks)

    def tracks(self, playlist_id):
        return self._tracks

    def album_tracks(self, browse_id):
        return self._tracks


@pytest.fixture
def client(tmp_path):
    c = MusicClient.__new__(MusicClient)
    c.search_api = FakeSearch([])
    c.extractor = FakeExtractor()
    c.watch = FakeWatch()
    c.library = FakeLibrary()
    c.player = FakePlayer()
    c.queue = []
    c.current = None
    c._playlist = []
    c._playlist_id = None
    c._cookies = None
    c._extractor_factory = StreamExtractor
    c._in_flight = set()
    c._play_lock = threading.Lock()
    c._download_progress = None
    c.cache = AudioCache(directory=tmp_path / "cache")
    return c


@pytest.fixture
def history():
    store = PlayHistoryStore()
    yield store
    store.close()


@pytest.fixture
def settings():
    store = SettingsStore()
    yield store
    store.close()


@pytest.fixture
def session(client, history, settings):
    return PlaybackSession(client, history, settings)


class TestSettingsRestore:
    def test_restores_saved_settings_onto_player(self, client, settings):
        settings.set(SETTING_VOLUME, 42)
        settings.set(SETTING_MUTED, True)
        settings.set(SETTING_LOOP, True)
        settings.set(SETTING_AUTO_NEXT, False)
        session = PlaybackSession(client, settings_store=settings)
        assert client.player.volume == 42
        assert client.player.muted is True
        assert client.loop is True
        assert session.auto_next is False

    def test_defaults_hold_on_a_fresh_store(self, client):
        session = PlaybackSession(client)
        assert client.player.volume == 80
        assert client.player.muted is False
        assert client.loop is False
        assert session.auto_next is True
        assert session.last_video_id == ""


class TestPlay:
    def test_play_query_skips_results_without_video_id(self, client, session, history):
        client.search_api = FakeSearch(
            [make_result(video_id="", title="An Artist"), make_result("v1")]
        )
        client.watch = FakeWatch([make_track("v1"), make_track("t1"), make_track("t2")])
        stream = session.play_query("some song")
        assert stream.video_id == "v1"
        assert client.player.played == [stream]
        assert session.last_video_id == "v1"
        assert [t.video_id for t in client.queue] == ["t1", "t2"]
        saved = history.most_recent()
        assert saved.video_id == "v1"
        assert saved.title == "Stream v1"

    def test_play_query_raises_when_nothing_playable(self, client, session):
        client.search_api = FakeSearch([make_result(video_id="")])
        with pytest.raises(PlayerError, match="No playable results"):
            session.play_query("nobody")
        assert not client.player.played

    def test_play_video_records_and_loads_queue(self, client, session, history):
        client.watch = FakeWatch([make_track("v1"), make_track("t1")])
        stream = session.play_video("v1", "Title")
        assert stream.video_id == "v1"
        assert history.most_recent().video_id == "v1"
        assert [t.video_id for t in client.queue] == ["t1"]

    def test_play_video_tolerates_queue_fetch_failure(self, client, session, history):
        client.watch = FakeWatch(error=PlayerError("boom"))
        stream = session.play_video("v1", "Title")
        assert stream.video_id == "v1"
        assert client.queue == []
        assert history.most_recent().video_id == "v1"

    def test_play_playlist_plays_first_and_queues_rest(self, client, session, history):
        client.library = FakeLibrary([make_track("p1"), make_track("p2")])
        stream = session.play_playlist("PL")
        assert stream.video_id == "p1"
        assert [t.video_id for t in client.queue] == ["p2"]
        assert history.most_recent().video_id == "p1"

    def test_play_album_plays_first_and_queues_rest(self, client, session, history):
        client.library = FakeLibrary([make_track("a1"), make_track("a2")])
        stream = session.play_album("MPREb_x")
        assert stream.video_id == "a1"
        assert [t.video_id for t in client.queue] == ["a2"]
        assert history.most_recent().video_id == "a1"

    def test_play_album_empty_raises(self, client, session):
        client.library = FakeLibrary([])
        with pytest.raises(PlayerError, match="Album is empty"):
            session.play_album("MPREb_x")

    def test_resume_last_returns_none_on_empty_history(self, session):
        assert session.resume_last() is None

    def test_resume_last_plays_most_recent(self, client, session, history):
        history.record(PlayedTrack(video_id="old", title="Old"))
        history.record(PlayedTrack(video_id="new", title="New"))
        stream = session.resume_last()
        assert stream.video_id == "new"
        assert client.player.played[-1].video_id == "new"
        assert history.most_recent().played == 2


class TestPlaylistRemovalSync:
    def test_removed_track_dropped_from_queue_and_loop_snapshot(self, client, session):
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        result = session.playlist_track_removed("PL", "p2")
        assert result == {"updated": True, "queued_removed": 1}
        assert [t.video_id for t in client.queue] == ["p3"]
        assert [t.video_id for t in client._playlist] == ["p1", "p3"]

    def test_removed_track_never_plays_again_on_loop(self, client, session):
        client.library = FakeLibrary([make_track("p1"), make_track("p2")])
        session.play_playlist("PL")  # plays p1, queues p2
        session.playlist_track_removed("PL", "p2")
        played = [session.next_track().video_id, session.next_track().video_id]
        assert "p2" not in played

    def test_loop_refill_after_removal_requeues_without_the_track(
        self, client, session
    ):
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        session.playlist_track_removed("PL", "p2")
        client.queue = []
        track = session.next_track()  # triggers loop_playlist refill
        assert track.video_id == "p1"
        assert [t.video_id for t in client.queue] == ["p3"]

    def test_removal_sync_only_applies_to_the_playing_playlist(self, client, session):
        client.library = FakeLibrary([make_track("p1"), make_track("p2")])
        session.play_playlist("PL")
        result = session.playlist_track_removed("OTHER", "p2")
        assert result == {"updated": False, "queued_removed": 0}
        assert [t.video_id for t in client.queue] == ["p2"]

    def test_removal_sync_after_watch_playlist_play_is_a_no_op(self, client, session):
        client.watch = FakeWatch([make_track("v1"), make_track("t1")])
        session.play_video("v1", "Title")  # watch/radio queue, not a playlist
        result = session.playlist_track_removed("PL", "t1")
        assert result == {"updated": False, "queued_removed": 0}
        assert [t.video_id for t in client.queue] == ["t1"]

    def test_album_play_is_not_synced_by_playlist_removal(self, client, session):
        client.library = FakeLibrary([make_track("a1"), make_track("a2")])
        session.play_album("MPREb_x")
        result = session.playlist_track_removed("MPREb_x", "a2")
        assert result == {"updated": False, "queued_removed": 0}
        assert [t.video_id for t in client.queue] == ["a2"]

    def test_currently_playing_track_is_not_stopped(self, client, session):
        client.library = FakeLibrary([make_track("p1"), make_track("p2")])
        session.play_playlist("PL")
        result = session.playlist_track_removed("PL", "p1")
        assert result["updated"] is True
        assert client.current.video_id == "p1"
        assert client.player.played[-1].video_id == "p1"

    def test_removes_every_occurrence(self, client, session):
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p2")]
        )
        # Simulate a playlist that already holds duplicates by hand.
        session.play_playlist("PL")  # plays p1; queue is [p2, p2]
        result = session.playlist_track_removed("PL", "p2")
        assert result == {"updated": True, "queued_removed": 2}
        assert client.queue == []


class TestAsyncPlay:
    def test_prepare_then_commit(self, client, session, history):
        """prepare_play downloads into cache (no AV), commit_play starts playback
        and records history -- the daemon's async play split."""
        client.watch = FakeWatch([make_track("v1"), make_track("t1")])
        stream = session.prepare_play("video_id", {"video_id": "v1", "title": "T"})
        assert stream.video_id == "v1"
        assert client.player.played == []  # not playing yet
        assert client.cache.lookup("v1") is not None  # but cached
        assert client.current is None

        session.commit_play(stream)
        assert client.player.played[-1].video_id == "v1"
        assert client.current.video_id == "v1"
        assert history.most_recent().video_id == "v1"
        assert session.last_video_id == "v1"

    def test_prepare_from_downloads_sets_context(self, client, session, tmp_path):
        """Regress: the daemon's async path (prepare/commit) must keep playback
        inside Downloads, mirroring play_download. It used to clear the context
        in commit_play, so Up-Next showed the network queue and `n` left the
        Downloads list."""
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1, d3

        stream = session.prepare_play(
            "video_id",
            {"video_id": "d2", "title": "Second", "from_downloads": True},
        )
        session.commit_play(stream)

        # up-next shows the remaining downloads, not the network queue
        assert [t["video_id"] for t in session.queue()] == ["d1", "d3"]
        assert session._downloads_context is not None
        session.next_track()
        assert client.current.video_id == "d1"  # stays inside Downloads

    def test_prepare_query_picks_first_playable(self, client, session):
        client.search_api = FakeSearch(
            [make_result(video_id="", title="Artist row"), make_result("vq")]
        )
        stream = session.prepare_play("query", {"query": "song"})
        assert stream.video_id == "vq"
        assert client.player.played == []

    def test_prepare_unknown_target_fails(self, client, session):
        with pytest.raises(PlayerError):
            session.prepare_play("queue_index", {"queue_index": 0})


class TestNextTrack:
    def test_advances_the_queue(self, client, session, history):
        client.queue = [make_track("t1"), make_track("t2")]
        track = session.next_track()
        assert track.video_id == "t1"
        assert client.player.played[-1].video_id == "t1"
        assert [t.video_id for t in client.queue] == ["t2"]
        assert history.most_recent().video_id == "t1"
        assert session.last_video_id == "t1"

    def test_loops_an_exhausted_playlist(self, client, session):
        client._playlist = [make_track("p1"), make_track("p2")]
        track = session.next_track()
        assert track.video_id == "p1"
        assert [t.video_id for t in client.queue] == ["p2"]

    def test_refills_via_radio_when_queue_is_empty(self, client, session):
        session.last_video_id = "cur"
        client.watch = FakeWatch(radio_tracks=[make_track("cur"), make_track("r1")])
        track = session.next_track()
        assert track.video_id == "r1"
        assert client.watch.calls == [("cur", True)]

    def test_radio_refill_failure_returns_none(self, client, session):
        session.last_video_id = "cur"
        client.watch = FakeWatch(error=PlayerError("boom"))
        assert session.next_track() is None

    def test_returns_none_when_nothing_anywhere(self, session):
        assert session.next_track() is None

    def test_play_errors_propagate(self, client, session):
        class BrokenExtractor:
            def resolve(self, video_id):
                raise PlayerError("nope")

        client.queue = [make_track("t1")]
        client.extractor = BrokenExtractor()
        client._extractor_factory = lambda *args, **kwargs: BrokenExtractor()
        with pytest.raises(PlayerError):
            session.next_track()

    def test_auto_next_stays_inside_downloads(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        # newest-first list: d2, d1, d3 (recorded last is newest/top).
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")

        session.play_download("d1", "First")
        assert client.current.video_id == "d1"
        assert session._downloads_context is not None

        session.next_track()  # auto-next after d1
        assert client.current.video_id == "d3"  # follows list order

        session.next_track()  # d3 is last -> wraps back to the first (d2)
        assert client.current.video_id == "d2"
        assert session._downloads_context is not None  # keeps looping

    def test_on_track_end_auto_advances_inside_downloads(
        self, client, session, tmp_path
    ):
        """Regress: natural track end (on_track_end clears ``client.current``
        before next_track) must still advance within Downloads, not stop/pause.
        Both fixes are required together."""
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1, d3

        session.play_download("d1", "First")
        assert client.current.video_id == "d1"
        assert session._downloads_context is not None

        session.on_track_end()  # player finished d1
        assert client.current.video_id == "d3"  # auto-advanced within Downloads
        assert session._downloads_context is not None

    def test_play_download_returns_played_stream(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d2", "Two")
        stream = session.play_download("d2", "Two")
        assert stream.video_id == "d2"

    def test_non_download_play_leaves_downloads_mode(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record(
            "d2",
            "Two",
        )
        client.downloads.record("d1", "One")

        session.play_download("d2", "Two")
        assert session._downloads_context is not None

        session.play_video("other", "Other")  # a non-downloads play
        assert session._downloads_context is None
        assert client.current.video_id == "other"

    def test_up_next_shows_remaining_downloads(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        # newest-first: d2, d1, d3
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")
        client.queue = [make_track("net1")]  # network queue must not leak in

        session.play_download("d1", "First")
        queue = session.queue()
        assert [t["video_id"] for t in queue] == ["d3"]  # d2,d1 already-done/current

    def test_up_next_queue_select_plays_download(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")

        session.play_download("d2", "Second")
        queue = session.queue()
        assert [t["video_id"] for t in queue] == ["d1", "d3"]

        session.play_queue_track(1)  # pick "d3" from the Up-Next panel
        assert client.current.video_id == "d3"
        assert [t["video_id"] for t in session.queue()] == []  # d3 was last

    def test_on_track_end_respects_auto_next_off(self, client, session):
        session.set_auto_next("off")
        client.current = StreamInfo(video_id="v0", title="T", stream_url="u")
        client.queue = [make_track("t1")]
        session.on_track_end()
        assert client.current is None
        assert not client.player.played

    def test_on_track_end_advances_when_on(self, client, session):
        client.current = StreamInfo(video_id="v0", title="T", stream_url="u")
        client.queue = [make_track("t1")]
        session.on_track_end()
        assert client.player.played[-1].video_id == "t1"


class TestManualQueue:
    def test_queue_add_puts_last_added_first(self, client, session):
        session.queue_add(video_id="q1", title="First")
        session.queue_add(video_id="q2", title="Second")
        assert [t["video_id"] for t in session.queue()] == ["q2", "q1"]

    def test_queue_add_resolves_query(self, client, session):
        client.search_api = FakeSearch([make_result("vq", "Found")])
        entry = session.queue_add(query="some song")
        assert entry["video_id"] == "vq"
        assert entry["title"] == "Found"
        assert [t["video_id"] for t in session.queue()] == ["vq"]

    def test_queue_add_skips_unplayable_results(self, client, session):
        client.search_api = FakeSearch([make_result(video_id="")])
        with pytest.raises(PlayerError, match="No playable results"):
            session.queue_add(query="artist only")
        assert session.queue() == []

    def test_queue_add_rejects_missing_and_double_targets(self, session):
        with pytest.raises(PlayerError):
            session.queue_add()
        with pytest.raises(PlayerError):
            session.queue_add(video_id="q1", query="song")

    def test_manual_queue_plays_before_the_auto_queue(self, client, session, history):
        client.queue = [make_track("t1")]
        session.queue_add(video_id="q1", title="Q1")
        session.queue_add(video_id="q2", title="Q2")
        assert session.next_track().video_id == "q2"  # last added first
        assert session.next_track().video_id == "q1"
        assert session.next_track().video_id == "t1"  # auto queue follows
        assert client.queue == []
        assert history.most_recent().video_id == "t1"

    def test_manual_queue_survives_a_watch_playlist_refresh(self, client, session):
        """Every play rebuilds the auto queue from the watch playlist; manual
        entries sit outside it and outlive the refresh."""
        client.watch = FakeWatch([make_track("w1")])
        session.queue_add(video_id="q1", title="Q1")
        session.play_video("v9", "New")
        assert _wait_queue(client, ["w1"])
        assert session.next_track().video_id == "q1"
        assert [t.video_id for t in client.queue] == ["w1"]
        assert [t["video_id"] for t in session.queue()] == ["w1"]

    def test_failed_manual_play_stays_queued(self, client, session):
        class BrokenExtractor:
            def resolve(self, video_id):
                raise PlayerError("nope")

        client.extractor = BrokenExtractor()
        client._extractor_factory = lambda *args, **kwargs: BrokenExtractor()
        session.queue_add(video_id="q1", title="Q1")
        with pytest.raises(PlayerError):
            session.next_track()
        assert [t["video_id"] for t in session.queue()] == ["q1"]

    def test_click_to_play_addresses_the_merged_view(self, client, session):
        client.queue = [make_track("t1"), make_track("t2")]
        session.queue_add(video_id="q1", title="Q1")
        session.queue_add(video_id="q2", title="Q2")
        # Merged Up-Next: q2, q1, t1, t2 — index 2 is the auto queue's head.
        stream = session.play_queue_track(2)
        assert stream.video_id == "t1"
        assert [t.video_id for t in client.queue] == ["t2"]
        assert [t["video_id"] for t in session.queue()] == ["q2", "q1", "t2"]
        stream = session.play_queue_track(0)
        assert stream.video_id == "q2"
        assert [t["video_id"] for t in session.queue()] == ["q1", "t2"]

    def test_play_queue_track_out_of_range(self, client, session):
        session.queue_add(video_id="q1", title="Q1")
        with pytest.raises(PlayerError, match="No track at queue index"):
            session.play_queue_track(5)

    def test_stop_clears_the_manual_queue(self, client, session):
        client.current = StreamInfo(video_id="v0", title="T", stream_url="u")
        session.queue_add(video_id="q1", title="Q1")
        session.stop()
        assert session.queue() == []
        assert client.current is None

    def test_prefetch_targets_the_manual_queue_front(self, client, session):
        session.queue_add(video_id="q1", title="Q1")
        client.queue = [make_track("t1")]
        session.record(StreamInfo(video_id="cur", title="Cur", stream_url="u"))
        assert _wait_cached(client.cache, "q1")
        assert client.cache.path_for("t1") is None

    def test_manual_track_interrupts_downloads_and_the_walk_resumes(
        self, client, session, tmp_path
    ):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1, d3

        session.play_download("d1", "First")
        session.queue_add(video_id="q1", title="Q1")
        session.queue_add(video_id="q2", title="Q2")

        assert session.next_track().video_id == "q2"  # manual jumps the queue
        assert session.next_track().video_id == "q1"
        assert session.next_track().video_id == "d3"  # walk resumes after d1
        assert session.next_track().video_id == "d2"  # then wraps
        assert session._downloads_context is not None

    def test_walk_stops_when_the_played_download_is_not_in_the_snapshot(
        self, client, session, tmp_path
    ):
        """A download outside the snapshot (e.g. beyond the recent-100 cut)
        must not inherit a bookmark from a previous walk's position."""
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1, d3

        session.play_download("d1", "First")
        session.play_download("ghost", "Not In Snapshot")
        assert session.next_track() is None
        assert session._downloads_context is None

    def test_up_next_shows_manual_then_remaining_downloads(
        self, client, session, tmp_path
    ):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1, d3

        session.play_download("d1", "First")
        session.queue_add(video_id="q1", title="Q1")
        assert [t["video_id"] for t in session.queue()] == ["q1", "d3"]

    def test_downloads_playback_never_fetches_the_watch_playlist(
        self, client, session, tmp_path
    ):
        """The downloads walk is driven by the local snapshot; the watch
        playlist fetch that used to run on every advance was wasted network."""
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d3", "Third")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")
        client.watch = FakeWatch([make_track("w1")])

        session.play_download("d1", "First")
        session.next_track()
        assert client.watch.calls == []
        assert client.queue == []


def _wait_cached(cache, video_id, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cache.path_for(video_id) is not None:
            return True
        time.sleep(0.02)
    return False


def _wait_queue(client, ids, timeout=2.0):
    """Wait for the background watch-playlist fetch to land in the queue."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if [t.video_id for t in client.queue] == ids:
            return True
        time.sleep(0.02)
    return False


class TestPrefetchNext:
    def test_prefetches_only_next_up_track(self, client, session):
        client.queue = [make_track("next1"), make_track("next2")]
        session.record(StreamInfo(video_id="cur", title="Cur", stream_url="u"))
        assert _wait_cached(client.cache, "next1")
        assert client.cache.path_for("next2") is None

    def test_skipped_when_auto_next_off(self, client, session):
        session.set_auto_next("off")
        client.queue = [make_track("t1")]
        session.record(StreamInfo(video_id="cur", title="Cur", stream_url="u"))
        time.sleep(0.1)
        assert client.cache.path_for("t1") is None

    def test_skipped_when_looping(self, client, session):
        # Loop replays the current track on end and never advances to queue[0],
        # so a speculative prefetch would be wasted network.
        session.set_loop("on")
        client.queue = [make_track("t1")]
        session.record(StreamInfo(video_id="cur", title="Cur", stream_url="u"))
        assert client.cache.path_for("t1") is None

    def test_skipped_when_queue_empty(self, client, session):
        client.queue = []
        session.record(StreamInfo(video_id="cur", title="Cur", stream_url="u"))
        assert client.cache.path_for("cur") is None


class TestControls:
    def test_transport_passthroughs(self, client, session):
        client.current = StreamInfo(video_id="v0", title="T", stream_url="u")
        session.pause()
        assert client.player.paused is True
        session.resume()
        assert client.player.paused is False
        session.toggle()
        assert client.player.paused is True

    def test_toggle_resumes_last_track_when_idle(self, client, session, history):
        history.record(PlayedTrack(video_id="old", title="Old"))
        client.current = None
        session.toggle()
        assert client.player.played[-1].video_id == "old"
        assert client.player.paused is False

    def test_seek_offset_and_position(self, client, session):
        client.current = StreamInfo(video_id="v0", title="T", stream_url="u")
        session.seek(position=42.0)
        session.seek(offset=5.0)
        assert client.player.seek_calls == [("seek", 42.0), ("relative", 5.0)]
        assert client.player.position == 47.0

    def test_seek_ignored_without_current_track(self, client, session):
        session.seek(position=42.0)
        session.seek(offset=5.0)
        assert client.player.seek_calls == []

    def test_set_volume_absolute_and_delta(self, client, session, settings):
        assert session.set_volume(volume=30) == 30
        assert settings.get_int(SETTING_VOLUME) == 30
        assert session.set_volume(delta=10) == 40
        assert settings.get_int(SETTING_VOLUME) == 40
        assert session.set_volume(delta=-100) == 0  # clamped by the player
        assert settings.get_int(SETTING_VOLUME) == 0

    def test_set_muted(self, client, session, settings):
        assert session.set_muted("on") is True
        assert client.player.muted is True
        assert settings.get_bool(SETTING_MUTED) is True
        assert session.set_muted("toggle") is False
        assert client.player.muted is False
        assert settings.get_bool(SETTING_MUTED) is False
        assert session.set_muted("off") is False

    def test_set_loop(self, client, session, settings):
        assert session.set_loop("on") is True
        assert client.loop is True
        assert settings.get_bool(SETTING_LOOP) is True
        assert session.set_loop("toggle") is False
        assert client.loop is False
        assert settings.get_bool(SETTING_LOOP) is False
        assert session.set_loop("off") is False

    def test_set_auto_next(self, session, settings):
        assert session.set_auto_next("off") is False
        assert session.auto_next is False
        assert settings.get_bool(SETTING_AUTO_NEXT) is False
        assert session.set_auto_next("toggle") is True
        assert session.auto_next is True
        assert settings.get_bool(SETTING_AUTO_NEXT) is True
        assert session.set_auto_next("on") is True

    def test_invalid_state_rejected(self, session):
        with pytest.raises(ValueError, match="Invalid state"):
            session.set_muted("maybe")


class TestStatus:
    def test_stopped(self, client, session):
        status = session.status()
        assert status == {
            "state": "stopped",
            "track": None,
            "position": 0.0,
            "duration": None,
            "volume": 80,
            "muted": False,
            "loop": False,
            "auto_next": True,
            "auto_next_v2": False,
            "auto_next_v2_ready": False,
            "rating": None,
            "queue": [],
        }

    def test_playing(self, client, session):
        client.watch = FakeWatch(
            [make_track("v1"), make_track("t1", artists=("A", "B"))]
        )
        session.play_video("v1", "Title")
        status = session.status()
        assert status["state"] == "playing"
        assert status["track"] == {
            "video_id": "v1",
            "title": "Stream v1",
            "artists": [],
            "duration": None,
            "auto_next_v2_score": None,
        }
        assert status["position"] == 0.5
        assert status["duration"] == 200.0
        assert status["queue"] == [
            {
                "video_id": "t1",
                "title": "Track One",
                "artists": ["A", "B"],
                "duration": "",
                "score": None,
            }
        ]
        session.pause()
        assert session.status()["state"] == "paused"

    def test_queue_dict_keys(self, client, session):
        client.queue = [make_track("t1", artists=("A",))]
        assert session.queue() == [
            {
                "video_id": "t1",
                "title": "Track One",
                "artists": ["A"],
                "duration": "",
                "score": None,
            }
        ]


class TestClearQueue:
    def test_clears_manual_and_auto_queue(self, client, session):
        client.queue = [make_track("t1"), make_track("t2")]
        session.queue_add(video_id="q1", title="Q1")
        dropped = session.clear_queue()
        assert dropped == 3
        assert session.queue() == []
        assert client.queue == []

    def test_clears_playlist_loop_snapshot(self, client, session):
        client._playlist = [make_track("p1"), make_track("p2")]
        client._playlist_id = "PL"
        client.queue = [make_track("p2")]
        session.clear_queue()
        assert client._playlist == []
        assert client._playlist_id is None
        # auto-next after the clear cannot re-queue the playlist
        assert client.loop_playlist() is False

    def test_clears_downloads_walk(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1
        session.play_download("d2", "Second")
        assert session.queue() and session._downloads_context is not None
        dropped = session.clear_queue()
        assert dropped == 1
        assert session.queue() == []
        assert session._downloads_context is None
        assert session._downloads_pos is None

    def test_returns_zero_when_already_empty(self, session):
        assert session.clear_queue() == 0
        assert session.queue() == []

    def test_turns_auto_next_off_and_persists_it(self, client, session, settings):
        session.clear_queue()
        assert session.auto_next is False
        assert settings.get_bool(SETTING_AUTO_NEXT, True) is False
        # a fresh session over the same store starts with auto-next off
        assert PlaybackSession(client, settings_store=settings).auto_next is False

    def test_nothing_plays_after_the_current_track(self, client, session, monkeypatch):
        _no_threads(monkeypatch)
        client.watch = FakeWatch(radio_tracks=[make_track("r1")])
        session.clear_queue()
        session.on_track_end()
        assert client.queue == []
        assert client.watch.calls == []

    def test_explicit_play_does_not_re_enable_auto_next(
        self, client, session, monkeypatch
    ):
        _no_threads(monkeypatch)
        client.watch = FakeWatch(radio_tracks=[make_track("r1")])
        session.clear_queue()
        session.play_video("v2", "Title")
        assert session.auto_next is False
        session.on_track_end()
        assert client.watch.calls == []

    def test_auto_next_on_restores_the_refill(self, client, session):
        client.watch = FakeWatch(radio_tracks=[make_track("r1")])
        session.clear_queue()
        session.set_auto_next("on")
        session.last_video_id = "v1"
        assert session.next_track() is not None
        assert client.watch.calls == [("v1", True)]

    def test_stale_up_next_fetch_does_not_resurrect_the_queue(
        self, client, session, monkeypatch
    ):
        threads = _no_threads(monkeypatch)
        client.watch = FakeWatch([make_track("v1"), make_track("t1")])
        session.play_video("v1", "Title")
        session.clear_queue()
        threads[0].target(*threads[0].args)  # the fetch lands after the clear
        assert client.queue == []
        assert client._playlist == []

    def test_download_play_drops_stale_auto_queue(self, client, session, tmp_path):
        from music_cli.storage.state import DownloadsStore

        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        assert len(client.queue) == 2
        session.play_download("d2", "Second")
        assert client.queue == []  # stale playlist remainder dropped up front
        assert client._playlist == []
        assert session.clear_queue() == 1  # only the remaining download


class FakeEmbedder:
    """Embedder seam: records calls, returns a canned unit vector."""

    model_id = "fake-model"

    def __init__(self):
        self.calls = []

    def embed_file(self, path):
        self.calls.append(str(path))
        return [1.0, 0.0]


def make_auto_next_v2_session(
    client, history, settings, tmp_path, *, enabled=True, ready=True
):
    """A session with an injected fake auto-next-v2 engine (no torch, tmp store)."""
    from music_cli.auto_next_v2.engine import AutoNextV2Engine
    from music_cli.auto_next_v2.store import AutoNextV2Store

    settings.set(SETTING_AUTO_NEXT, True)
    if enabled:
        settings.set("auto_next_v2_enabled", True)
    embedder = FakeEmbedder()
    engine = AutoNextV2Engine(
        AutoNextV2Store(tmp_path / "auto-next-v2.db"),
        embedder,
        ready_check=lambda: ready,
    )
    session = PlaybackSession(client, history, settings, auto_next_v2_engine=engine)
    return session, engine, embedder


def seed_embeddings(store, vectors):
    for video_id, vector in vectors.items():
        store.upsert_embedding(video_id, "fake-model", vector)


def cache_track(client, video_id):
    """Put a fake audio file for ``video_id`` into the client's cache."""
    from music_cli.storage.cache import TrackMeta

    src = client.cache.directory / f"src-{video_id}"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"audio")
    client.cache.commit(
        video_id, TrackMeta(title=f"Stream {video_id}", ext="m4a"), src=src
    )


class TestAutoNextV2:
    def test_status_evicts_idle_model(self, client, history, settings, tmp_path):
        session, engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        calls = []
        engine.unload_if_idle = lambda *args, **kwargs: calls.append(1) or False
        session.status()
        assert calls == [1]

    def test_disabling_unloads_without_waiting(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        waits = []
        engine.unload = lambda wait=True: waits.append(wait) or True
        assert session.set_auto_next_v2("off") is False
        assert waits == [False]

    def test_queue_entries_carry_ranked_scores(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = [
            make_track("bad"),
            make_track("good"),
            make_track("raw"),
        ]
        entries = session.queue()
        assert [e["video_id"] for e in entries] == ["good", "bad", "raw"]
        assert isinstance(entries[0]["score"], float)
        assert isinstance(entries[1]["score"], float)
        assert entries[0]["score"] > entries[1]["score"]
        assert entries[2]["score"] is None  # unembedded rest: unscored

    def test_current_track_score_needs_feedback(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (0.9, 0.1), "other": (1.0, 0.0)},
        )
        # No feedback yet: no preference vector, so no score (not a
        # trivial self-dot of 1.0 from the fallback).
        assert session.status()["track"]["auto_next_v2_score"] is None
        session.set_feedback("other", "like")
        score = session.status()["track"]["auto_next_v2_score"]
        assert isinstance(score, float)
        assert score > 0.9

    def test_recently_played_liked_track_is_not_a_candidate(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        # The liked track was played two tracks ago: it sits in the recent
        # window, so neither the queue scan nor the liked injection may
        # offer it again (the reported replay bug).
        session._recent_video_ids = ["liked1", "other1", "cur"]
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "liked1": (1.0, 0.0), "good": (0.9, 0.1)},
        )
        session.set_feedback("liked1", "like")
        client.queue = [make_track("liked1"), make_track("good")]
        embeddings = session.auto_next_v2_store.all_embeddings("fake-model")
        assert session._auto_next_v2_candidate_ids(embeddings, "cur") == ["good"]

    def test_track_meta_prefers_queue_over_placeholder_cache(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        from music_cli.storage.cache import TrackMeta

        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        target = client.cache.tmp_path("abc")
        src = type(target)(f"{target}.m4a")
        src.write_bytes(b"audio")
        client.cache.commit(
            "abc",
            TrackMeta(title="abc", artists=(), duration=None, ext="m4a"),
            src=src,
        )
        client.queue = [
            make_track("abc", title="Real Queue Title", artists=("Queue Artist",))
        ]
        assert session._track_meta("abc") == (
            "Real Queue Title",
            ["Queue Artist"],
            None,
        )

    def test_auto_next_v2_pick_beats_radio_fallback(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.watch = FakeWatch(radio_tracks=[make_track("radio1")])
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        # YouTube queued "bad" first; auto-next-v2 reranks the live queue, so the
        # embedded "good" (similar to current) plays instead.
        client.queue = [make_track("bad"), make_track("good")]
        client.player.position = 190.0  # heard it out: completion, not a skip
        picked = session.next_track()
        assert picked.video_id == "good"
        assert client.current.video_id == "good"
        assert client.watch.calls == []  # radio refill never consulted
        assert [t.video_id for t in client.queue] == ["bad"]  # played entry popped

    def test_refilled_radio_queue_is_reranked_before_popping(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        """Queue exhausted: the radio refill must be reranked before playing
        from it, not popped classically as ``queue[0]``. Regression: the
        refill-triggering track used to bypass reranking even when the
        fresh queue contained already-embedded candidates."""
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = []  # YouTube queue exhausted
        client.watch = FakeWatch(radio_tracks=[make_track("bad"), make_track("good")])
        client.player.position = 190.0  # heard it out: completion, not a skip
        picked = session.next_track()
        assert client.watch.calls == [("cur", True)]  # radio refill fetched
        assert picked.video_id == "good"  # reranked refill, not queue[0]
        assert client.current.video_id == "good"
        assert [t.video_id for t in client.queue] == ["bad"]

    def test_natural_end_advances_with_only_auto_next_v2_on(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        """Regression: v2 replaces classic auto-next, so a natural track end
        must advance (to the reranked pick) even when the classic switch was
        turned off earlier — the gate used to check the classic switch only,
        leaving a v2-enabled session idle at the end of every track."""
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.set_auto_next("off")
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = [make_track("bad"), make_track("good")]
        session.on_track_end()  # natural end: no manual skip involved
        assert client.current.video_id == "good"
        kinds = [e.kind for e in session.auto_next_v2_store.feedback_events("cur")]
        assert kinds == ["complete"]

    def test_clear_queue_turns_off_auto_next_v2_too(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        """``queue clear`` promises nothing plays after the current track, so
        it must disable v2 auto-advance as well — otherwise the cleared
        session would still rerank/refill and play on at track end."""
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        client.queue = [make_track("t1")]
        played_before = list(client.player.played)
        session.clear_queue()
        assert session.auto_next is False
        assert session.auto_next_v2 is False
        assert settings.get_bool("auto_next_v2_enabled", True) is False
        client.queue = [make_track("t1")]  # even a refilled queue must not play
        session.on_track_end()
        assert client.current is None
        assert client.player.played == played_before

    def test_local_track_outside_queue_and_not_liked_is_not_picked(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        # A highly-ranked embedded LOCAL track: not in the YouTube queue and
        # not liked, so it is no longer a auto-next-v2 candidate at all.
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "local-good": (0.99, 0.01)},
        )
        client.queue = [make_track("watch1"), make_track("watch2")]
        picked = session.next_track()
        assert picked.video_id == "watch1"  # classic queue order fallback
        assert client.current.video_id == "watch1"

    def test_manual_queue_still_first(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store, {"cur": (1.0, 0.0), "good": (0.9, 0.1)}
        )
        session.queue_add(video_id="manual", title="Manual")
        session.next_track()
        assert client.current.video_id == "manual"

    def test_downloads_walk_untouched(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        from music_cli.storage.state import DownloadsStore

        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.downloads = DownloadsStore(tmp_path / "downloads.db")
        client.downloads.record("d1", "First")
        client.downloads.record("d2", "Second")  # newest-first: d2, d1
        session.play_download("d1", "First")
        seed_embeddings(
            session.auto_next_v2_store,
            {"d1": (1.0, 0.0), "d2": (0.0, 1.0), "good": (0.9, 0.1)},
        )
        session.next_track()  # Downloads walk wraps/nexts inside the list
        assert client.current.video_id == "d2"

    def test_playlist_context_suppresses_auto_next_v2(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        # Even though p3 is embedded and would rerank above p2, the explicit
        # playlist order is kept while its queue is non-empty — including
        # after the loop refill re-queues the playlist.
        seed_embeddings(
            session.auto_next_v2_store,
            {"p1": (1.0, 0.0), "p2": (0.0, 1.0), "p3": (0.9, 0.1)},
        )
        client.player.position = 190.0
        session.next_track()
        assert client.current.video_id == "p2"  # playlist order kept
        client.player.position = 190.0
        session.next_track()
        assert client.current.video_id == "p3"
        client.player.position = 190.0
        session.next_track()  # queue empty: no auto-next-v2 candidates, loop refill
        assert client.current.video_id == "p1"
        client.player.position = 190.0
        session.next_track()  # refilled playlist still suppresses auto-next-v2
        assert client.current.video_id == "p2"

    def test_early_manual_next_logs_skip_and_natural_end_logs_complete(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("early", "Early")
        client.player.position = 5.0  # 5 s into a 200 s track
        session.next_track()
        kinds = [e.kind for e in session.auto_next_v2_store.feedback_events("early")]
        assert kinds == ["skip"]

        session.play_video("full", "Full")
        client.player.position = 200.0
        session.on_track_end()
        kinds = [e.kind for e in session.auto_next_v2_store.feedback_events("full")]
        assert kinds == ["complete"]

    def test_mostly_listened_manual_next_is_not_a_skip(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("mid", "Mid")
        client.player.position = 100.0  # half of 200 s: neither skip nor complete
        session.next_track()
        assert session.auto_next_v2_store.feedback_events("mid") == []

    def test_disabled_uses_classic_fallback(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, enabled=False
        )
        client.watch = FakeWatch(radio_tracks=[make_track("radio1")])
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        session.next_track()
        assert client.current.video_id == "radio1"

    def test_not_ready_uses_classic_fallback(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, ready=False
        )
        client.watch = FakeWatch(radio_tracks=[make_track("radio1")])
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        session.next_track()
        assert client.current.video_id == "radio1"

    def test_disabling_stops_lazy_embedding(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        cache_track(client, "t2")
        session.play_video("t1", "One")
        session._embed_current("t1")  # synchronous stand-in for the bg thread
        assert len(embedder.calls) == 1

        assert session.set_auto_next_v2("off") is False
        session.play_video("t2", "Two")
        session._embed_current("t2")
        assert len(embedder.calls) == 1  # zero new calls after disable
        assert not session.auto_next_v2_store.has_embedding("t2", "fake-model")

    def test_reload_auto_next_v2_picks_up_external_flip(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        settings.set("auto_next_v2_enabled", False)
        state = session.reload_auto_next_v2()
        assert state["enabled"] is False
        assert state["model_ready"] is False
        session.play_video("t1", "One")
        session._embed_current("t1")
        assert embedder.calls == []

    def test_set_auto_next_v2_on_requires_model(
        self, client, history, settings, tmp_path
    ):
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, enabled=False, ready=False
        )
        with pytest.raises(PlayerError, match="auto-next-v2 enable"):
            session.set_auto_next_v2("on")
        assert session.auto_next_v2 is False

    def test_lazy_embed_stores_embedding_and_skips_known(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        session.play_video("t1", "One")
        session._embed_current("t1")
        assert session.auto_next_v2_store.get_embedding("t1", "fake-model") == (
            1.0,
            0.0,
        )
        session._embed_current("t1")  # already indexed: no second pass
        assert len(embedder.calls) == 1

    def test_feedback_toggle_and_status_rating(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        assert session.set_feedback("", "like") == {
            "video_id": "cur",
            "rating": "like",
            "auto_next_v2_enabled": True,
        }
        assert session.status()["rating"] == "like"
        # Pressing the same rating again clears it.
        assert session.set_feedback("cur", "like")["rating"] is None
        assert session.status()["rating"] is None
        assert session.set_feedback("cur", "dislike")["rating"] == "dislike"
        assert session.set_feedback("cur", "clear")["rating"] is None
        with pytest.raises(PlayerError, match="unknown feedback kind"):
            session.set_feedback("cur", "meh")

    def test_recommendation_feedback_leaves_track_rating_alone(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        session.set_feedback("cur", "like")
        data = session.set_feedback("cur", "rec_bad")
        assert data == {
            "video_id": "cur",
            "rating": "like",
            "recommendation": "rec_bad",
            "auto_next_v2_enabled": True,
        }
        assert session.auto_next_v2_store.latest_rating("cur") == "like"
        assert session.set_feedback("cur", "rec_good")["recommendation"] == "rec_good"
        assert session.auto_next_v2_store.latest_rating("cur") == "like"

    def test_panel_shows_auto_next_v2_queue_and_matches_next_pick(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        # Embedded queue tracks are reranked first; unembedded YouTube queue
        # tracks follow in their original order.
        client.queue = [
            make_track("watch1"),
            make_track("bad"),
            make_track("watch2"),
            make_track("good"),
        ]
        shown = [entry["video_id"] for entry in session.queue()]
        assert shown == ["good", "bad", "watch1", "watch2"]
        client.player.position = 190.0
        session.next_track()
        assert client.current.video_id == "good"

    def test_panel_manual_queue_still_first_with_auto_next_v2(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store, {"cur": (1.0, 0.0), "good": (0.9, 0.1)}
        )
        client.queue = [make_track("good")]
        session.queue_add(video_id="manual", title="Manual")
        shown = [entry["video_id"] for entry in session.queue()]
        assert shown == ["manual", "good"]

    def test_panel_shows_playlist_queue_while_playlist_active(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        seed_embeddings(
            session.auto_next_v2_store,
            {"p1": (1.0, 0.0), "good": (0.9, 0.1), "bad": (0.0, 1.0)},
        )
        shown = [entry["video_id"] for entry in session.queue()]
        assert shown == ["p2", "p3"]  # explicit playlist order wins in panel too

    def test_panel_falls_back_to_watch_queue_without_candidates(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store, {"cur": (1.0, 0.0)}
        )  # pool too small
        client.queue = [make_track("watch1")]
        shown = [entry["video_id"] for entry in session.queue()]
        assert shown == ["watch1"]

    def test_panel_auto_next_v2_queue_updates_on_feedback(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        # "bad" is in the current track's genre neighbourhood but not so
        # close to "good" that disliking "good" hard-filters it too.
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0, 0.0), "good": (1.0, 0.3, 0.0), "bad": (1.0, 0.0, 0.6)},
        )
        client.queue = [make_track("good"), make_track("bad")]
        assert session.queue()[0]["video_id"] == "good"
        session.set_feedback("good", "dislike")
        shown = [entry["video_id"] for entry in session.queue()]
        assert "good" not in shown

    def test_queue_track_below_liked_floor_is_removed(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        # Likes at 0° and ~37° put the preference query at ~18°, with the
        # liked floor at cosine ~0.85 (~32° away). Both queue tracks are in
        # the current track's genre neighbourhood, but "bad" (-25°) sits
        # below the floor, so it is removed from picks and the panel while
        # "good" (~18°) stays.
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "liked-a": (1.0, 0.0),
                "liked-b": (0.8, 0.6),
                "good": (0.9511, 0.3090),
                "bad": (0.9063, -0.4226),
            },
        )
        client.queue = [make_track("good"), make_track("bad")]
        session.set_feedback("liked-a", "like")
        session.set_feedback("liked-b", "like")
        picks = session._auto_next_v2_picks()
        assert "bad" not in picks
        assert picks[0] == "good"
        assert "liked-a" in picks
        shown = [entry["video_id"] for entry in session.queue()]
        assert "bad" not in shown
        assert shown[0] == "good"

    def test_warm_pool_embeds_youtube_queue_tracks(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(session.auto_next_v2_store, {"cur": (1.0, 0.0)})
        client.queue = [make_track("q1"), make_track("q2"), make_track("q3")]
        session._warm_auto_next_v2_pool()
        for video_id in ("q1", "q2", "q3"):
            assert session.auto_next_v2_store.has_embedding(video_id, "fake-model")
        assert {path.rsplit("/", 1)[-1] for path in embedder.calls} == {
            "q1.m4a",
            "q2.m4a",
            "q3.m4a",
        }
        # Warmed tracks are now ranked candidates, ahead of any leftovers.
        shown = [entry["video_id"] for entry in session.queue()]
        assert set(shown) == {"q1", "q2", "q3"}

    def test_warm_pool_does_nothing_when_disabled(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, enabled=False
        )
        session.play_video("cur", "Current")
        client.queue = [make_track("q1")]
        session._warm_auto_next_v2_pool()
        assert embedder.calls == []
        assert not session.auto_next_v2_store.has_embedding("q1", "fake-model")

    def test_every_fourth_auto_next_v2_play_picks_a_liked_track(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        # All vectors sit in the current track's genre neighbourhood: the
        # preference direction (the two likes' average, ~(1, 0.25)) is the
        # queue tracks' direction, so they outrank the individual likes on
        # ordinary plays, while the likes stay in-neighbourhood for the
        # every-4th liked-first play.
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "aaa-liked": (1.0, 0.0),
                "liked": (1.0, 0.5),
                "q1": (1.0, 0.25),
                "q2": (1.0, 0.25),
                "q3": (1.0, 0.25),
                "q4": (1.0, 0.25),
            },
        )
        client.queue = [make_track(f"q{i}") for i in range(1, 5)]
        session.set_feedback("aaa-liked", "like")
        session.set_feedback("liked", "like")
        played = []
        for _ in range(4):
            client.player.position = 190.0  # completion, not a skip
            played.append(session.next_track().video_id)
        # Queue tracks rerank first; the 4th auto-next-v2 play tries liked first.
        assert played[:3] == ["q1", "q2", "q3"]
        assert played[3] in {"aaa-liked", "liked"}
        assert session.auto_next_v2_store.latest_rating(played[3]) == "like"
        assert session._auto_next_v2_play_count == 4

    def test_auto_next_v2_play_counter_resets_on_toggle_and_reload(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session._auto_next_v2_play_count = 3
        session.reload_auto_next_v2()
        assert session._auto_next_v2_play_count == 0
        session._auto_next_v2_play_count = 3
        session.set_auto_next_v2("off")
        assert session._auto_next_v2_play_count == 0

    def test_same_artist_penalty_demotes_candidate(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        history.record(
            PlayedTrack(video_id="recent1", title="Recent", artists=("Shared Artist",))
        )
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "same-artist": (0.9, 0.1),
                "other": (0.85, 0.15),
            },
        )
        client.queue = [
            make_track("same-artist", artists=("Shared Artist",)),
            make_track("other", artists=("Someone Else",)),
        ]
        picked = session.next_track()
        assert picked.video_id == "other"

    def test_play_queue_track_uses_displayed_auto_next_v2_index(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = [
            make_track("bad"),
            make_track("good"),
            make_track("rest"),
        ]
        # Displayed: auto-next-v2-ranked [good, bad], then unembedded rest.
        assert [e["video_id"] for e in session.queue()] == ["good", "bad", "rest"]
        stream = session.play_queue_track(0)  # displayed head, not queue[0]
        assert stream.video_id == "good"
        assert client.current.video_id == "good"
        assert [t.video_id for t in client.queue] == ["bad", "rest"]
        # The unembedded-rest entry resolves by video id too.
        assert [e["video_id"] for e in session.queue()] == ["bad", "rest"]
        stream = session.play_queue_track(1)
        assert stream.video_id == "rest"
        assert client.current.video_id == "rest"
        assert [t.video_id for t in client.queue] == ["bad"]

    def test_play_queue_track_plays_displayed_liked_entry(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "liked": (1.0, 0.0)},
        )
        client.queue = [make_track("good")]
        session.set_feedback("liked", "like")
        # The liked track is injected ahead of the queue track it outranks.
        assert [e["video_id"] for e in session.queue()] == ["liked", "good"]
        stream = session.play_queue_track(0)
        assert stream.video_id == "liked"
        assert client.current.video_id == "liked"
        assert [t.video_id for t in client.queue] == ["good"]  # queue untouched

    def test_prefetch_targets_auto_next_v2_top_pick(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        threads = _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = [make_track("bad"), make_track("good")]
        threads.clear()
        session._prefetch_next()
        assert [thread.args for thread in threads] == [("good",)]

    def test_prefetch_runs_with_only_auto_next_v2_on(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        """With classic auto-next off but v2 on, the next (reranked) track is
        still prefetched ahead of the automatic advance."""
        threads = _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.set_auto_next("off")
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {"cur": (1.0, 0.0), "good": (0.9, 0.1), "bad": (1.0, 0.4)},
        )
        client.queue = [make_track("bad"), make_track("good")]
        threads.clear()
        session._prefetch_next()
        assert [thread.args for thread in threads] == [("good",)]

    def test_warm_suppressed_in_playlist_context(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        threads = _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.library = FakeLibrary([make_track("p1"), make_track("p2")])
        session.play_playlist("PL")
        threads.clear()
        session._kick_auto_next_v2_warm()
        assert threads == []  # no warming while an explicit playlist plays
        session._playlist_context = False
        session._kick_auto_next_v2_warm()
        assert len(threads) == 1

    def test_feedback_recorded_while_disabled(self, client, session):
        # The plain session fixture: auto-next-v2 off, no engine injected.
        session.play_video("cur", "Current")
        result = session.set_feedback("", "like")
        assert result["rating"] == "like"
        assert result["auto_next_v2_enabled"] is False
        assert session.auto_next_v2_store.latest_rating("cur") == "like"
        assert session.status()["auto_next_v2"] is False
        assert session.status()["rating"] == "like"

    # -- same-genre gating --------------------------------------------------

    def test_other_genre_liked_track_neither_candidate_nor_played(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "good": (0.9, 0.1),
                "other-liked": (0.0, 1.0),
            },
        )
        session.set_feedback("other-liked", "like")
        client.queue = [make_track("good")]
        embeddings = session.auto_next_v2_store.all_embeddings("fake-model")
        assert session._auto_next_v2_candidate_ids(embeddings, "cur") == ["good"]
        assert [e["video_id"] for e in session.queue()] == ["good"]
        # Even on the every-4th liked-first play, the other-genre like is
        # never injected or played.
        session._auto_next_v2_play_count = 3
        client.player.position = 190.0
        picked = session.next_track()
        assert picked.video_id == "good"

    def test_same_genre_liked_track_still_injected_and_played(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "good": (0.9, 0.1),
                "liked-same": (1.0, 0.2),
            },
        )
        session.set_feedback("liked-same", "like")
        client.queue = [make_track("good")]
        embeddings = session.auto_next_v2_store.all_embeddings("fake-model")
        assert "liked-same" in session._auto_next_v2_candidate_ids(embeddings, "cur")
        assert session.queue()[0]["video_id"] == "liked-same"
        client.player.position = 190.0
        picked = session.next_track()
        assert picked.video_id == "liked-same"
        assert client.current.video_id == "liked-same"

    def test_other_genre_queue_track_not_selected_by_v2(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "cur": (1.0, 0.0),
                "good": (0.9, 0.1),
                "other-queue": (0.0, 1.0),
            },
        )
        # Classic order would pop other-queue first; v2 must skip it.
        client.queue = [make_track("other-queue"), make_track("good")]
        embeddings = session.auto_next_v2_store.all_embeddings("fake-model")
        assert session._auto_next_v2_candidate_ids(embeddings, "cur") == ["good"]
        client.player.position = 190.0
        picked = session.next_track()
        assert picked.video_id == "good"
        assert [t.video_id for t in client.queue] == ["other-queue"]

    # -- cancellation-safe embedding ----------------------------------------

    def test_embed_current_stores_nothing_when_generation_flips_mid_embed(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        session.play_video("t1", "One")
        generation = session._auto_next_v2_generation

        def flipping(path):
            embedder.calls.append(str(path))
            session._auto_next_v2_generation += 1
            return [1.0, 0.0]

        embedder.embed_file = flipping
        version = session._auto_next_v2_cache_version
        session._embed_current("t1", generation)
        assert len(embedder.calls) == 1
        assert not session.auto_next_v2_store.has_embedding("t1", "fake-model")
        # Invalidation only happens when a result is actually stored.
        assert session._auto_next_v2_cache_version == version

    def test_embed_current_stores_nothing_when_disabled_mid_embed(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        session.play_video("t1", "One")
        generation = session._auto_next_v2_generation

        def disabling(path):
            embedder.calls.append(str(path))
            session.set_auto_next_v2("off")
            return [1.0, 0.0]

        embedder.embed_file = disabling
        session._embed_current("t1", generation)
        assert len(embedder.calls) == 1
        assert session.auto_next_v2 is False
        assert not session.auto_next_v2_store.has_embedding("t1", "fake-model")

    def test_embed_current_after_close_stores_nothing_and_reopens_nothing(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        session.play_video("t1", "One")
        generation = session._auto_next_v2_generation
        client.close = lambda: None  # the fake client has no downloads store
        session.close()
        assert session._closed is True
        assert session.auto_next_v2_store._conn is None
        session._embed_current("t1", generation)
        assert embedder.calls == []
        assert session.auto_next_v2_store._conn is None

    # -- classic switch coherence -------------------------------------------

    def test_v2_enabled_session_starts_with_classic_auto_next_off(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        # make_auto_next_v2_session seeds classic on; v2 being enabled in
        # __init__ must turn it off and persist that.
        assert session.auto_next is False
        assert settings.get_bool(SETTING_AUTO_NEXT, True) is False
        assert session._should_auto_advance is True  # v2 alone advances

    def test_turning_v2_off_leaves_classic_off_and_no_auto_advance(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        assert session.set_auto_next_v2("off") is False
        assert session.auto_next is False
        assert session._should_auto_advance is False

    def test_reload_with_v2_enabled_turns_classic_off_and_reports_indexed(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, enabled=False
        )
        assert session.set_auto_next("on") is True
        session.auto_next_v2_store.upsert_embedding("v1", "fake-model", [1.0, 0.0])
        session.auto_next_v2_store.upsert_embedding("v2", "other-model", [1.0, 0.0])
        settings.set("auto_next_v2_enabled", True)
        state = session.reload_auto_next_v2()
        assert state["enabled"] is True
        assert state["auto_next"] is False
        # Indexed counts only the engine's current model_id.
        assert state["indexed"] == 1
        assert session.auto_next is False
        assert settings.get_bool(SETTING_AUTO_NEXT, True) is False

    # -- background backfill --------------------------------------------------

    def test_reload_starts_background_backfill(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        threads = _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path, enabled=False
        )
        settings.set("auto_next_v2_enabled", True)
        threads.clear()
        state = session.reload_auto_next_v2()
        assert state["enabled"] is True
        backfill = [
            thread
            for thread in threads
            if getattr(thread.target, "__name__", "") == "_auto_next_v2_backfill_worker"
        ]
        assert len(backfill) == 1
        assert backfill[0].args == (session._auto_next_v2_generation,)

    def test_backfill_worker_embeds_cached_invalidates_and_prunes(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(session.auto_next_v2_store, {"cur": (1.0, 0.0)})
        cache_track(client, "q2")
        cache_track(client, "q1")
        client.queue = [make_track("q2"), make_track("q1")]
        # Only "cur" is embedded, so the panel still shows classic order.
        assert [e["video_id"] for e in session.queue()] == ["q2", "q1"]
        now = time.time()
        store = session.auto_next_v2_store
        store.record_feedback("old-skip", "skip", created_at=now - 200 * 24 * 3600)
        store.record_feedback("recent-skip", "skip", created_at=now)
        store.record_feedback("old-like", "like", created_at=now - 200 * 24 * 3600)
        version = session._auto_next_v2_cache_version

        session._auto_next_v2_backfill_worker(session._auto_next_v2_generation)

        assert store.has_embedding("q1", "fake-model")
        assert store.has_embedding("q2", "fake-model")
        # Progress invalidated the ranking cache, so the newly indexed
        # tracks now appear ranked (tie-break by id reverses queue order).
        assert session._auto_next_v2_cache_version > version
        shown = session.queue()
        assert [e["video_id"] for e in shown] == ["q1", "q2"]
        assert all(isinstance(e["score"], float) for e in shown)
        # Retention: old implicit rows pruned, explicit/recent rows kept.
        kinds = {(e.video_id, e.kind) for e in store.feedback_events()}
        assert ("old-skip", "skip") not in kinds
        assert ("recent-skip", "skip") in kinds
        assert ("old-like", "like") in kinds
        # A second pass does not re-embed already-indexed tracks.
        calls = len(embedder.calls)
        session._auto_next_v2_backfill_worker(session._auto_next_v2_generation)
        assert len(embedder.calls) == calls

    def test_backfill_worker_does_nothing_when_disabled_or_stale(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        cache_track(client, "t1")
        old_generation = session._auto_next_v2_generation
        session.set_auto_next_v2("off")
        session._auto_next_v2_backfill_worker(old_generation)
        assert embedder.calls == []
        assert not session.auto_next_v2_store.has_embedding("t1", "fake-model")

        session.set_auto_next_v2("on")
        stale_generation = session._auto_next_v2_generation
        session.reload_auto_next_v2()  # bumps the generation
        session._auto_next_v2_backfill_worker(stale_generation)
        assert embedder.calls == []
        assert not session.auto_next_v2_store.has_embedding("t1", "fake-model")

    def test_backfill_worker_on_error_logs_warning(
        self, client, history, settings, tmp_path, monkeypatch, caplog
    ):
        _no_threads(monkeypatch)
        session, _engine, embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        seed_embeddings(session.auto_next_v2_store, {"cur": (1.0, 0.0)})
        cache_track(client, "bad1")

        def boom(path):
            raise RuntimeError("decode boom")

        embedder.embed_file = boom
        with caplog.at_level(logging.WARNING, logger="music_cli.session"):
            session._auto_next_v2_backfill_worker(session._auto_next_v2_generation)
        assert "bad1" in caplog.text
        assert "decode boom" in caplog.text
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        assert not session.auto_next_v2_store.has_embedding("bad1", "fake-model")

    # -- implicit outcomes while disabled -------------------------------------

    def test_disabled_session_logs_no_implicit_outcomes_but_feedback_works(
        self, client, session
    ):
        session.play_video("early", "Early")
        client.player.position = 5.0  # would be an early skip if v2 were on
        session.next_track()
        assert session.auto_next_v2_store.feedback_events("early") == []

        session.play_video("full", "Full")
        client.player.position = 200.0
        session.on_track_end()
        assert session.auto_next_v2_store.feedback_events("full") == []

        # Explicit ratings still record while v2 is off.
        result = session.set_feedback("full", "like")
        assert result["rating"] == "like"
        assert session.auto_next_v2_store.latest_rating("full") == "like"

    # -- display limit + playlist context -------------------------------------

    def test_queue_display_limit_caps_picks_and_next_plays_head(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        session.play_video("cur", "Current")
        vectors = {"cur": (1.0, 0.0)}
        for index in range(60):
            vectors[f"q{index:02d}"] = (1.0, 0.1)
        seed_embeddings(session.auto_next_v2_store, vectors)
        client.queue = [make_track(f"q{index:02d}") for index in range(60)]
        shown = session.queue()
        assert len(shown) == 50
        head = shown[0]["video_id"]
        client.player.position = 190.0
        picked = session.next_track()
        assert picked.video_id == head
        assert client.current.video_id == head

    def test_playlist_context_survives_v2_liked_play_after_exhaustion(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        client.library = FakeLibrary(
            [make_track("p1"), make_track("p2"), make_track("p3")]
        )
        session.play_playlist("PL")
        seed_embeddings(
            session.auto_next_v2_store,
            {
                "p1": (1.0, 0.0),
                "p2": (1.0, 0.0),
                "p3": (1.0, 0.0),
                "liked1": (0.9, 0.1),
            },
        )
        session.set_feedback("liked1", "like")
        assert session.next_track().video_id == "p2"
        assert session.next_track().video_id == "p3"
        # Queue exhausted: the same-genre liked track plays via v2...
        assert session.next_track().video_id == "liked1"
        assert session._playlist_context is True
        # ...and the loop refill stays in playlist order, not reranked.
        assert session.next_track().video_id == "p1"
        assert session.next_track().video_id == "p2"
        assert session.next_track().video_id == "p3"

    def test_record_does_not_kick_warm_pool(
        self, client, history, settings, tmp_path, monkeypatch
    ):
        threads = _no_threads(monkeypatch)
        session, _engine, _embedder = make_auto_next_v2_session(
            client, history, settings, tmp_path
        )
        threads.clear()
        session.play_video("cur", "Current")
        assert all(
            getattr(thread.target, "__name__", "") != "_warm_auto_next_v2_pool"
            for thread in threads
        )
