from __future__ import annotations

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
    def test_removed_track_dropped_from_queue_and_loop_snapshot(
        self, client, session
    ):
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

    def test_removal_sync_only_applies_to_the_playing_playlist(
        self, client, session
    ):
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
        }
        assert status["position"] == 0.5
        assert status["duration"] == 200.0
        assert status["queue"] == [
            {
                "video_id": "t1",
                "title": "Track One",
                "artists": ["A", "B"],
                "duration": "",
            }
        ]
        session.pause()
        assert session.status()["state"] == "paused"

    def test_queue_dict_keys(self, client, session):
        client.queue = [make_track("t1", artists=("A",))]
        assert session.queue() == [
            {"video_id": "t1", "title": "Track One", "artists": ["A"], "duration": ""}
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
