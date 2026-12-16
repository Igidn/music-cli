"""Dispatch tests for the daemon: no sockets, no AVFoundation."""

from __future__ import annotations

import threading
import time
from collections import deque

import pytest

from music_cli import daemon as daemon_module
from music_cli.core.errors import PlayerError
from music_cli.daemon import (
    _apply_media_commands,
    _AsyncPlay,
    _dispatch_media_command,
    _download_hook,
    _flush_subscriber,
    _is_async_play,
    _is_cached_play,
    _PlaySuperseded,
    _resolve_pending_plays,
    _should_async_play,
    _spawn_async_play,
    _starts_or_replaces_playback,
    _supersede_pending_plays,
    handle_request,
)
from music_cli.player.base import MediaCommand


class FakePlayer:
    def __init__(self):
        self.volume = 80


class FakeClient:
    def __init__(self):
        self.current = None
        self.player = FakePlayer()
        self.cache = None


class FakeSession:
    """Records every call in order; canned status/queue in the frozen shape."""

    def __init__(self):
        self.calls = []
        self.client = FakeClient()
        self.fail_with = None
        self.resume_last_result = None
        self.muted = False
        self.loop = False
        self.auto_next = True
        self.auto_next_v2 = True
        self._ratings = {}
        self._status = {
            "state": "playing",
            "track": {"video_id": "abc", "title": "Some Song"},
            "position": 12.0,
            "duration": 200.0,
            "volume": 80,
            "muted": False,
            "loop": False,
            "auto_next": True,
            "queue": 3,
        }
        self._queue = [
            {"video_id": "t1", "title": "Track One"},
            {"video_id": "t2", "title": "Track Two"},
        ]

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if self.fail_with is not None:
            raise self.fail_with

    def names(self):
        return [name for name, _, _ in self.calls]

    def play_query(self, query):
        self._record("play_query", query)

    def play_video(self, video_id, title=""):
        self._record("play_video", video_id, title)

    def play_playlist(self, playlist_id, start_index=0):
        self._record("play_playlist", playlist_id, start_index)

    def play_album(self, album_id, start_index=0):
        self._record("play_album", album_id, start_index)

    def play_queue_track(self, index):
        self._record("play_queue_track", index)

    def queue_add(self, *, video_id="", title="", query=""):
        self._record("queue_add", video_id=video_id, title=title, query=query)
        return {"video_id": video_id or query, "title": title or "Found"}

    def stop(self):
        self._record("stop")

    def resume_last(self):
        self._record("resume_last")
        return self.resume_last_result

    def on_track_end(self):
        self._record("on_track_end")

    def next_track(self):
        self._record("next_track")
        return None

    def pause(self):
        self._record("pause")

    def resume(self):
        self._record("resume")

    def toggle(self):
        self._record("toggle")

    def seek(self, *, offset=None, position=None):
        self._record("seek", offset=offset, position=position)

    def set_volume(self, *, volume=None, delta=None):
        self._record("set_volume", volume=volume, delta=delta)
        if volume is not None:
            self.client.player.volume = volume
        return self.client.player.volume

    def _apply(self, current, state):
        return {"on": True, "off": False}.get(state, not current)

    def set_muted(self, state):
        self._record("set_muted", state)
        self.muted = self._apply(self.muted, state)
        return self.muted

    def set_loop(self, state):
        self._record("set_loop", state)
        self.loop = self._apply(self.loop, state)
        return self.loop

    def set_auto_next(self, state):
        self._record("set_auto_next", state)
        self.auto_next = self._apply(self.auto_next, state)
        return self.auto_next

    def set_feedback(self, video_id, kind):
        self._record("set_feedback", video_id, kind)
        target = video_id or "abc"
        if kind in ("rec_good", "rec_bad"):
            return {
                "video_id": target,
                "rating": self._ratings.get(target),
                "recommendation": kind,
                "auto_next_v2_enabled": self.auto_next_v2,
            }
        current = self._ratings.get(target)
        rating = None if (kind == "clear" or kind == current) else kind
        if rating is None:
            self._ratings.pop(target, None)
        else:
            self._ratings[target] = rating
        return {
            "video_id": target,
            "rating": rating,
            "auto_next_v2_enabled": self.auto_next_v2,
        }

    def reload_auto_next_v2(self):
        self._record("reload_auto_next_v2")
        if self.auto_next_v2:
            self.auto_next = False
        return {
            "enabled": self.auto_next_v2,
            "model_ready": True,
            "indexed": 3,
            "auto_next": self.auto_next,
        }

    def status(self):
        return self._status

    def queue(self):
        return self._queue

    def clear_queue(self):
        self._record("clear_queue")
        dropped = len(self._queue)
        self._queue = []
        return dropped

    def close(self):
        self._record("close")

    def remove_download(self, video_id):
        self._record("remove_download", video_id)

    def playlist_track_removed(self, playlist_id, video_id):
        self._record("playlist_track_removed", playlist_id, video_id)
        return {"updated": True, "queued_removed": 1}

    def commit_play(self, stream):
        self._record("commit_play", stream)
        self.client.current = stream


class FakeConn:
    """A socket stand-in: records sent responses and whether it was closed."""

    def __init__(self):
        self.sent = []
        self.closed = False

    def sendall(self, payload: bytes) -> None:
        self.sent.append(payload)

    def close(self) -> None:
        self.closed = True

    def messages(self) -> list[dict]:
        import json

        return [json.loads(payload) for payload in self.sent]


@pytest.fixture
def session():
    return FakeSession()


def test_play_by_query(session):
    response = handle_request(session, {"cmd": "play", "query": "some song"})
    assert response == {"ok": True, "data": session._status}
    assert ("play_query", ("some song",), {}) in session.calls


def test_play_by_video_id(session):
    response = handle_request(session, {"cmd": "play", "video_id": "abc"})
    assert response["ok"] is True
    assert session.calls == [("play_video", ("abc", ""), {})]


def test_play_by_playlist_id(session):
    response = handle_request(session, {"cmd": "play", "playlist_id": "PL123"})
    assert response["ok"] is True
    assert session.calls == [("play_playlist", ("PL123", 0), {})]


def test_play_by_album_id(session):
    response = handle_request(
        session, {"cmd": "play", "album_id": "MPREb_123", "album_index": 2}
    )
    assert response["ok"] is True
    assert session.calls == [("play_album", ("MPREb_123", 2), {})]


def test_play_flags_applied_before_play(session):
    response = handle_request(
        session,
        {"cmd": "play", "query": "x", "volume": 50, "loop": True, "auto_next": False},
    )
    assert response["ok"] is True
    assert session.names() == ["set_volume", "set_loop", "set_auto_next", "play_query"]
    assert session.calls[0] == ("set_volume", (), {"volume": 50, "delta": None})
    assert session.calls[1] == ("set_loop", ("on",), {})
    assert session.calls[2] == ("set_auto_next", ("off",), {})


def test_play_without_target_fails(session):
    response = handle_request(session, {"cmd": "play"})
    assert response["ok"] is False
    assert session.calls == []


def test_play_with_multiple_targets_fails(session):
    response = handle_request(session, {"cmd": "play", "query": "a", "video_id": "b"})
    assert response["ok"] is False
    assert session.calls == []


@pytest.mark.parametrize("index", [0, 2])
def test_play_by_queue_index(session, index):
    response = handle_request(session, {"cmd": "play", "queue_index": index})
    assert response["ok"] is True
    assert session.calls == [("play_queue_track", (index,), {})]


def test_play_queue_index_with_another_target_fails(session):
    response = handle_request(
        session, {"cmd": "play", "queue_index": 0, "playlist_id": "PL1"}
    )
    assert response["ok"] is False
    assert session.calls == []


def test_feedback_defaults_to_current_track(session):
    response = handle_request(session, {"cmd": "feedback", "kind": "like"})
    assert response["ok"] is True
    assert response["data"] == {
        "video_id": "abc",
        "rating": "like",
        "auto_next_v2_enabled": True,
    }
    assert session.calls == [("set_feedback", ("", "like"), {})]


def test_feedback_explicit_video_and_toggle_off(session):
    handle_request(session, {"cmd": "feedback", "kind": "dislike", "video_id": "v9"})
    response = handle_request(
        session, {"cmd": "feedback", "kind": "dislike", "video_id": "v9"}
    )
    # Pressing the same rating again clears it.
    assert response["data"]["rating"] is None
    assert session.calls == [
        ("set_feedback", ("v9", "dislike"), {}),
        ("set_feedback", ("v9", "dislike"), {}),
    ]


def test_feedback_unknown_kind_rejected(session):
    response = handle_request(session, {"cmd": "feedback", "kind": "meh"})
    assert response["ok"] is False
    assert "unknown feedback kind" in response["error"]
    assert session.calls == []


def test_recommendation_feedback_dispatch(session):
    response = handle_request(session, {"cmd": "feedback", "kind": "rec_good"})
    assert response["ok"] is True
    assert response["data"]["recommendation"] == "rec_good"
    assert response["data"]["rating"] is None
    assert session.calls == [("set_feedback", ("", "rec_good"), {})]


def test_auto_next_v2_reload_dispatch(session):
    response = handle_request(session, {"cmd": "auto_next_v2_reload"})
    assert response == {
        "ok": True,
        "data": {
            "enabled": True,
            "model_ready": True,
            "indexed": 3,
            "auto_next": False,
        },
    }
    assert session.names() == ["reload_auto_next_v2"]


def test_feedback_and_auto_next_v2_reload_do_not_supersede(session):
    # Rating must not cancel an in-flight play/next.
    assert not _starts_or_replaces_playback("feedback", {"kind": "like"})
    assert not _starts_or_replaces_playback("auto_next_v2_reload", {})


def test_queue_add_dispatch(session):
    response = handle_request(
        session, {"cmd": "queue_add", "video_id": "v1", "title": "Song"}
    )
    assert response["ok"] is True
    assert response["data"] == {"video_id": "v1", "title": "Song"}
    assert session.calls == [
        ("queue_add", (), {"video_id": "v1", "title": "Song", "query": ""})
    ]


def test_queue_add_reports_session_errors(session):
    session.fail_with = PlayerError("queue add needs a query or a video id")
    response = handle_request(session, {"cmd": "queue_add", "query": "song"})
    assert response["ok"] is False
    assert "queue add needs" in response["error"]


def test_play_playlist_with_start_index(session):
    response = handle_request(
        session, {"cmd": "play", "playlist_id": "PL1", "playlist_index": 3}
    )
    assert response["ok"] is True
    assert session.calls == [("play_playlist", ("PL1", 3), {})]


def test_play_video_with_title(session):
    response = handle_request(
        session, {"cmd": "play", "video_id": "abc", "title": "Song"}
    )
    assert response["ok"] is True
    assert session.calls == [("play_video", ("abc", "Song"), {})]


@pytest.mark.parametrize("cmd", ["pause", "toggle", "next"])
def test_simple_transport_dispatch(session, cmd):
    response = handle_request(session, {"cmd": cmd})
    assert response == {"ok": True, "data": session._status}
    method = "next_track" if cmd == "next" else cmd
    assert session.calls == [(method, (), {})]


@pytest.mark.parametrize(
    "command,expected",
    [
        (MediaCommand("pause"), ("pause", (), {})),
        (MediaCommand("toggle"), ("toggle", (), {})),
        (MediaCommand("next"), ("next_track", (), {})),
        (
            MediaCommand("previous"),
            ("seek", (), {"offset": None, "position": 0.0}),
        ),
        (MediaCommand("stop"), ("stop", (), {})),
        (
            MediaCommand("seek", position=42.5),
            ("seek", (), {"offset": None, "position": 42.5}),
        ),
    ],
)
def test_media_command_dispatch(session, command, expected):
    _dispatch_media_command(session, command)
    assert session.calls == [expected]


def test_media_play_resumes_current_track(session):
    session.client.current = object()
    _dispatch_media_command(session, MediaCommand("play"))
    assert session.calls == [("resume", (), {})]


def test_media_play_falls_back_to_history(session):
    session.resume_last_result = object()
    _dispatch_media_command(session, MediaCommand("play"))
    assert session.calls == [("resume_last", (), {})]


def test_media_play_with_empty_history_is_a_noop(session):
    _dispatch_media_command(session, MediaCommand("play"))
    assert session.calls == [("resume_last", (), {})]


def test_media_command_failure_does_not_escape(session):
    session.fail_with = PlayerError("boom")
    _dispatch_media_command(session, MediaCommand("toggle"))
    assert session.calls == [("toggle", (), {})]


class FakeMedia:
    """Minimal MediaControl surface for serve-loop tests."""

    def __init__(self, commands):
        self.commands = commands
        self.updates = []

    def drain(self):
        commands, self.commands = self.commands, []
        return commands

    def update(self, status):
        self.updates.append(status)


def test_media_next_supersedes_a_pending_play(session):
    conn = FakeConn()
    slot = _AsyncPlay(conn, {"cmd": "play", "video_id": "slow"}, generation=1)
    pending = {conn: slot}
    eof = threading.Event()
    eof.set()

    generation, handled = _apply_media_commands(
        session, FakeMedia([MediaCommand("next")]), pending, eof, 1
    )

    assert handled is True
    assert generation == 2
    assert slot.cancelled.is_set()
    assert pending == {}
    assert not eof.is_set()
    assert session.names() == ["next_track"]


def test_media_play_keeps_a_pending_play(session):
    # A fetch in flight has already stopped the old player, so resuming it is a
    # no-op: cancelling the user's selection would leave the daemon silent.
    session.client.current = object()
    conn = FakeConn()
    slot = _AsyncPlay(conn, {"cmd": "play", "video_id": "slow"}, generation=1)
    pending = {conn: slot}
    eof = threading.Event()

    generation, handled = _apply_media_commands(
        session, FakeMedia([MediaCommand("play")]), pending, eof, 1
    )

    assert handled is True
    assert generation == 1
    assert not slot.cancelled.is_set()
    assert pending == {conn: slot}
    assert session.names() == ["resume"]


def test_media_pause_keeps_a_pending_play(session):
    conn = FakeConn()
    slot = _AsyncPlay(conn, {"cmd": "play", "video_id": "slow"}, generation=1)
    pending = {conn: slot}
    eof = threading.Event()

    generation, handled = _apply_media_commands(
        session, FakeMedia([MediaCommand("pause")]), pending, eof, 1
    )

    assert handled is True
    assert generation == 1
    assert not slot.cancelled.is_set()
    assert pending == {conn: slot}
    assert session.names() == ["pause"]


def test_no_media_commands_reports_nothing_handled(session):
    generation, handled = _apply_media_commands(
        session, FakeMedia([]), {}, threading.Event(), 7
    )
    assert (generation, handled) == (7, False)


def test_resume_with_current_track(session):
    session.client.current = object()
    response = handle_request(session, {"cmd": "resume"})
    assert response == {"ok": True, "data": session._status}
    assert session.calls == [("resume", (), {})]


def test_resume_idle_with_history(session):
    session.resume_last_result = object()
    response = handle_request(session, {"cmd": "resume"})
    assert response["ok"] is True
    assert session.calls == [("resume_last", (), {})]


def test_resume_idle_with_empty_history(session):
    response = handle_request(session, {"cmd": "resume"})
    assert response["ok"] is False
    assert "nothing to resume" in response["error"]


def test_seek_offset(session):
    response = handle_request(session, {"cmd": "seek", "offset": -10.0})
    assert response["ok"] is True
    assert session.calls == [("seek", (), {"offset": -10.0, "position": None})]


def test_seek_position(session):
    response = handle_request(session, {"cmd": "seek", "position": 42.5})
    assert response["ok"] is True
    assert session.calls == [("seek", (), {"offset": None, "position": 42.5})]


def test_seek_without_args_fails(session):
    response = handle_request(session, {"cmd": "seek"})
    assert response["ok"] is False
    assert session.calls == []


def test_volume_level(session):
    response = handle_request(session, {"cmd": "volume", "level": 50})
    assert response == {"ok": True, "data": {"volume": 50}}
    assert session.calls == [("set_volume", (), {"volume": 50, "delta": None})]


def test_volume_delta(session):
    response = handle_request(session, {"cmd": "volume", "delta": -5})
    assert response == {"ok": True, "data": {"volume": 80}}
    assert session.calls == [("set_volume", (), {"volume": None, "delta": -5})]


def test_volume_without_args_fails(session):
    response = handle_request(session, {"cmd": "volume"})
    assert response["ok"] is False
    assert session.calls == []


@pytest.mark.parametrize(
    "cmd,state,expected",
    [
        ("mute", "on", True),
        ("mute", "off", False),
        ("mute", "toggle", True),
        ("loop", "on", True),
        ("loop", "toggle", True),
        ("auto_next", "off", False),
        ("auto_next", "toggle", False),
    ],
)
def test_state_toggles(session, cmd, state, expected):
    response = handle_request(session, {"cmd": cmd, "state": state})
    assert response == {"ok": True, "data": {cmd: expected}}
    method = "set_muted" if cmd == "mute" else f"set_{cmd}"
    assert session.calls == [(method, (state,), {})]


@pytest.mark.parametrize("cmd", ["mute", "loop", "auto_next"])
def test_state_bad_value_fails(session, cmd):
    response = handle_request(session, {"cmd": cmd, "state": "maybe"})
    assert response["ok"] is False
    assert session.calls == []


def test_status_passthrough(session):
    response = handle_request(session, {"cmd": "status"})
    assert response["ok"] is True
    assert response["data"] is session._status


def test_queue_passthrough(session):
    response = handle_request(session, {"cmd": "queue"})
    assert response["ok"] is True
    assert response["data"] is session._queue


def test_queue_clear_dispatch(session):
    response = handle_request(session, {"cmd": "queue_clear"})
    assert response == {"ok": True, "data": {"cleared": 2}}
    assert session.names() == ["clear_queue"]


def test_queue_clear_reports_session_errors(session):
    session.fail_with = PlayerError("nope")
    response = handle_request(session, {"cmd": "queue_clear"})
    assert response["ok"] is False
    assert "nope" in response["error"]


def test_stop_keeps_daemon_alive_and_returns_status(session):
    response = handle_request(session, {"cmd": "stop"})
    assert response == {"ok": True, "data": session._status}
    assert session.names() == ["stop"]


def test_quit_returns_null_payload(session):
    assert handle_request(session, {"cmd": "quit"}) == {"ok": True, "data": None}
    assert session.calls == []


def test_unknown_command(session):
    response = handle_request(session, {"cmd": "explode"})
    assert response["ok"] is False
    assert "explode" in response["error"]


def test_remove_download_dispatch(session):
    response = handle_request(session, {"cmd": "remove_download", "video_id": "abc"})
    assert response == {"ok": True, "data": None}
    assert ("remove_download", ("abc",), {}) in session.calls


def test_playlist_track_removed_dispatch(session):
    response = handle_request(
        session,
        {"cmd": "playlist_track_removed", "playlist_id": "PL1", "video_id": "abc"},
    )
    assert response == {"ok": True, "data": {"updated": True, "queued_removed": 1}}
    assert ("playlist_track_removed", ("PL1", "abc"), {}) in session.calls


def test_playlist_track_removed_missing_keys_fails_cleanly(session):
    response = handle_request(session, {"cmd": "playlist_track_removed"})
    assert response["ok"] is False


class FakeRpc:
    """Stands in for the daemon's Discord presence manager."""

    def __init__(self):
        self.reloads = 0
        self.state = {
            "enabled": True,
            "application_id": "123456789012345678",
            "connected": True,
            "error": None,
        }

    def reload(self):
        self.reloads += 1
        return self.state


def test_rpc_reload_dispatch(session):
    rpc = FakeRpc()
    response = handle_request(session, {"cmd": "rpc_reload"}, rpc)
    assert response == {"ok": True, "data": rpc.state}
    assert rpc.reloads == 1


def test_rpc_reload_without_manager(session):
    response = handle_request(session, {"cmd": "rpc_reload"})
    assert response["ok"] is False
    assert "not available" in response["error"]


def test_player_error_becomes_error_response(session):
    session.fail_with = PlayerError("no streams found")
    response = handle_request(session, {"cmd": "play", "query": "x"})
    assert response == {"ok": False, "error": "no streams found"}


def test_unexpected_error_never_escapes(session):
    session.fail_with = RuntimeError("a bug")
    response = handle_request(session, {"cmd": "pause"})
    assert response["ok"] is False
    assert "a bug" in response["error"]


class _FakeSub:
    """Writable fake subscriber: collects pushed lines, no blocking."""

    def __init__(self):
        self.lines = []

    def send(self, chunk: bytes) -> int:
        self.lines.append(chunk)
        return len(chunk)


class _SlowSub:
    """Subscriber whose send is slow, so flushes overlap across threads."""

    def __init__(self):
        self.lines = []

    def send(self, chunk: bytes) -> int:
        time.sleep(0.001)
        self.lines.append(chunk)
        return len(chunk)


def test_concurrent_push_and_flush_never_pops_empty():
    """Worker-thread pushes racing the serve loop's flush must not crash.

    Regression: a long track's download progress hook flushes subscriber
    buffers on the worker thread while the serve loop drains them between
    requests; the unsynchronised check-then-pop raised
    ``IndexError: pop from an empty deque`` and aborted the download.
    """
    sub = _SlowSub()
    subscribers = {sub: deque()}
    hook = _download_hook(subscribers)
    stop = threading.Event()
    errors: list[Exception] = []

    def hammer():
        while not stop.is_set():
            try:
                hook({"status": "downloading", "downloaded_bytes": 1})
            except Exception as error:  # noqa: BLE001 — the assertion reports it
                errors.append(error)
                return

    worker = threading.Thread(target=hammer, daemon=True)
    worker.start()
    try:
        for _ in range(200):
            with daemon_module._subscriber_lock:
                for conn in list(subscribers.keys()):
                    _flush_subscriber(conn, subscribers)
    finally:
        stop.set()
        worker.join(5)
    assert errors == []


def test_download_hook_pushes_percent():
    sub = _FakeSub()
    subscribers = {sub: deque()}
    hook = _download_hook(subscribers)
    hook({"status": "downloading", "downloaded_bytes": 500, "total_bytes": 1000})
    assert sub.lines == [b'{"event": "download", "percent": 50, "downloaded": 500}\n']


def test_is_async_play_routes_single_track_targets_only():
    assert _is_async_play({"cmd": "play", "video_id": "v"}) is True
    assert _is_async_play({"cmd": "play", "query": "q"}) is True
    assert _is_async_play({"cmd": "play", "playlist_id": "PL"}) is False
    assert _is_async_play({"cmd": "play", "album_id": "MPREb_x"}) is False
    assert _is_async_play({"cmd": "play", "queue_index": 0}) is False


def test_spawn_async_play_stops_current_track():
    """Requesting a new track must stop the old audio immediately.

    The async play path resolves+downloads in the background; if playback
    weren't stopped at request time the previous track would keep playing
    until the download finished and the new one committed.
    """

    class Player:
        def __init__(self):
            self.stops = 0

        def stop(self):
            self.stops += 1

    class Client:
        def __init__(self):
            self.player = Player()

    class Session:
        def __init__(self):
            self.client = Client()

        def prepare_play(self, target, request, progress=None):
            raise PlayerError("not prepared in test")

    slot = _spawn_async_play(Session(), {"cmd": "play", "video_id": "v"}, conn=object())
    # The stop happens synchronously at spawn, on the serve-loop thread.
    assert slot.client.player.stops == 1
    # And the background worker still runs (and fails cleanly) afterwards.
    assert slot.ready.wait(2)
    assert (
        _is_async_play({"cmd": "play", "video_id": "v", "playlist_id": "PL"}) is False
    )


def test_cached_play_is_detected_without_network(session, tmp_path):
    video = tmp_path / "track.m4a"

    class Cache:
        def path_for(self, video_id):
            return video if video_id == "downloaded" else None

    session.client.cache = Cache()
    assert _is_cached_play(session, {"cmd": "play", "video_id": "downloaded"})
    assert not _is_cached_play(session, {"cmd": "play", "video_id": "missing"})
    # A query needs a search first, so it is never a direct cached play.
    assert not _is_cached_play(session, {"cmd": "play", "query": "downloaded"})
    # The serve loop must start a cached track inline, never on the worker.
    assert not _should_async_play(session, {"cmd": "play", "video_id": "downloaded"})
    assert _should_async_play(session, {"cmd": "play", "video_id": "missing"})
    # No cache at all (tests/headless clients): fall back to the async path.
    session.client.cache = None
    assert not _is_cached_play(session, {"cmd": "play", "video_id": "downloaded"})
    assert _should_async_play(session, {"cmd": "play", "video_id": "downloaded"})


@pytest.mark.parametrize(
    "cmd,payload,expected",
    [
        ("play", {"cmd": "play", "video_id": "v"}, True),
        ("play", {"cmd": "play", "query": "q"}, True),
        ("play", {"cmd": "play", "queue_index": 0}, True),
        ("play", {"cmd": "play"}, False),
        ("play", {"cmd": "play", "video_id": "v", "query": "q"}, False),
        ("next", {"cmd": "next"}, True),
        ("stop", {"cmd": "stop"}, True),
        ("resume", {"cmd": "resume"}, True),
        ("download", {"cmd": "download", "video_id": "v"}, False),
        ("status", {"cmd": "status"}, False),
    ],
)
def test_starts_or_replaces_playback(cmd, payload, expected):
    assert _starts_or_replaces_playback(cmd, payload) is expected


def test_superseded_play_never_commits(session):
    """A fetch that finishes after the user picked another track is dropped.

    Regression: plays resolved in the background and committed in completion
    order, so a slow (offline) fetch could replace the downloaded track the
    user selected while it was still trying.
    """
    conn = FakeConn()
    slot = _AsyncPlay(conn, {"cmd": "play", "video_id": "slow"}, generation=1)
    slot.stream = object()
    slot.ready.set()

    _resolve_pending_plays(session, {conn: slot}, generation=2)

    assert "commit_play" not in session.names()
    assert conn.messages() == [
        {"ok": False, "error": "superseded by a newer play request", "superseded": True}
    ]
    assert conn.closed


def test_supersede_pending_plays_cancels_and_replies():
    conn = FakeConn()
    slot = _AsyncPlay(conn, {"cmd": "play", "video_id": "slow"}, generation=1)
    pending = {conn: slot}

    _supersede_pending_plays(pending)

    assert slot.cancelled.is_set()
    assert pending == {}
    assert conn.messages()[0]["superseded"] is True
    assert conn.closed


def test_cancelled_slot_aborts_download_progress():
    """Cancelling stops a yt-dlp download instead of fetching it for nothing."""
    slot = _AsyncPlay(FakeConn(), {"cmd": "play", "video_id": "slow"})
    slot.cancelled.set()
    with pytest.raises(_PlaySuperseded):
        slot.progress({"status": "downloading", "downloaded_bytes": 1})


def test_download_hook_skips_unknown_total_and_other_statuses():
    sub = _FakeSub()
    subscribers = {sub: deque()}
    hook = _download_hook(subscribers)
    hook({"status": "downloading", "downloaded_bytes": 500})
    assert sub.lines == [b'{"event": "download", "percent": null, "downloaded": 500}\n']
    # finished is pushed so the TUI can clear the download status line.
    hook({"status": "finished"})
    assert len(sub.lines) == 2
    assert b'"finished": true' in sub.lines[1]
