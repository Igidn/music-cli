from __future__ import annotations

import json

import pytest

import music_cli.cli as cli
from music_cli import build_parser, ipc
from music_cli.core.errors import PlayerError
from music_cli.storage.state import (
    SETTING_AUTO_NEXT_V2,
    SETTING_DISCORD_RPC,
    SETTING_DISCORD_RPC_APP_ID,
    PlayedTrack,
    PlayHistoryStore,
    SettingsStore,
)
from music_cli.yt.extract import PlaylistTrack
from music_cli.yt.lyrics import Lyrics
from music_cli.yt.playlists import LibraryPlaylist
from music_cli.yt.search import SearchResult

STATUS = {
    "state": "playing",
    "track": {"video_id": "abc", "title": "Some Song", "artists": ["Some Artist"]},
    "position": 72.0,
    "duration": 201.0,
    "volume": 80,
    "muted": False,
    "loop": False,
    "auto_next": True,
    "queue": [
        {
            "video_id": "q1",
            "title": "Next One",
            "artists": ["Artist B"],
            "duration": "2:01",
        },
    ],
}


def parse(*argv):
    return build_parser().parse_args(list(argv))


def make_result(video_id="abc", title="Some Song"):
    return SearchResult(
        result_type="song",
        title=title,
        artists=["Some Artist"],
        album="An Album",
        duration="3:21",
        video_id=video_id,
        browse_id="",
        year="2024",
        raw={},
    )


class FakeDaemon:
    """Records IPC requests and answers with canned responses."""

    def __init__(self):
        self.requests = []
        self.data = dict(STATUS)
        self.ok = True
        self.error = "boom"

    def send(self, request, timeout=30.0):
        self.requests.append(request)
        if not self.ok:
            return {"ok": False, "error": self.error}
        return {"ok": True, "data": self.data}

    def send_play(self, request, timeout=180.0, on_progress=None):
        return self.send(request)


@pytest.fixture
def daemon(monkeypatch):
    fake = FakeDaemon()
    monkeypatch.setattr(
        ipc, "ensure_daemon", lambda cookies=None, volume=None: None, raising=False
    )
    monkeypatch.setattr(ipc, "send_request", fake.send, raising=False)
    monkeypatch.setattr(ipc, "send_play_request", fake.send_play, raising=False)
    return fake


class FakeLibrary:
    authenticated = True

    def __init__(self):
        self.calls = []

    def playlists(self):
        return [LibraryPlaylist("PL1", "My Mix", "12")]

    def tracks(self, playlist_id):
        self.calls.append(("tracks", playlist_id))
        return [
            PlaylistTrack(
                video_id="t1",
                title="Track One",
                artists=["Artist A"],
                duration="3:00",
            )
        ]

    def create_playlist(self, title):
        self.calls.append(("create", title))
        return "PLNEW"

    def rename_playlist(self, playlist_id, title):
        self.calls.append(("rename", playlist_id, title))

    def add_tracks(self, playlist_id, video_ids):
        self.calls.append(("add", playlist_id, video_ids))

    def remove_track(self, playlist_id, video_id):
        self.calls.append(("remove", playlist_id, video_id))


class FakeClient:
    def __init__(self):
        self.library = FakeLibrary()
        self.search_calls = []
        self.results = [make_result()]

    def search(self, query, limit=20, filter=None):
        self.search_calls.append((query, limit, filter))
        return self.results


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(cli, "build_client", lambda args: client)
    return client


class TestArgParsing:
    # Only the grammar not exercised by the command tests below: the
    # playlist target with its flags, seek/volume value syntax and the
    # rejects. Everything else is covered by running the command.

    def test_play_playlist_with_flags(self):
        args = parse("play", "--playlist", "PL1", "--no-auto-next", "--volume", "50")
        assert args.playlist == "PL1"
        assert args.auto_next is False
        assert args.play_volume == 50

    def test_seek_values(self):
        assert parse("seek", "+5").value == ("offset", 5.0)
        assert parse("seek", "-5").value == ("offset", -5.0)
        assert parse("seek", "90").value == ("position", 90.0)

    def test_volume_values(self):
        assert parse("volume", "65").value == ("level", 65)
        assert parse("volume", "+5").value == ("delta", 5)
        assert parse("volume", "-5").value == ("delta", -5)

    def test_play_requires_a_target(self):
        with pytest.raises(SystemExit) as error:
            parse("play")
        assert error.value.code == 2

    def test_play_rejects_multiple_targets(self):
        with pytest.raises(SystemExit) as error:
            parse("play", "query", "--video-id", "abc")
        assert error.value.code == 2

    def test_seek_rejects_junk(self):
        with pytest.raises(SystemExit) as error:
            parse("seek", "junk")
        assert error.value.code == 2

    def test_queue_add_grammar(self):
        args = parse("queue", "add", "some", "song")
        assert args.queue_command == "add"
        assert args.query == ["some", "song"]
        assert args.video_id is None

    def test_queue_add_video_id_grammar(self):
        args = parse("queue", "add", "--video-id", "vid")
        assert args.queue_command == "add"
        assert args.query == []
        assert args.video_id == "vid"

    def test_queue_clear_grammar(self):
        args = parse("queue", "clear")
        assert args.queue_command == "clear"

    def test_queue_clear_json_grammar(self):
        args = parse("queue", "clear", "--json")
        assert args.queue_command == "clear"
        assert args.json is True


class TestDaemonCommands:
    def test_play_with_video_id_and_loop(self, daemon, capsys):
        assert cli.run(parse("play", "--video-id", "abc", "--loop")) == 0
        assert daemon.requests == [{"cmd": "play", "video_id": "abc", "loop": True}]
        out = capsys.readouterr().out
        assert "Playing" in out
        assert "Some Song" in out

    def test_play_query(self, daemon):
        assert cli.run(parse("play", "never gonna")) == 0
        assert daemon.requests == [{"cmd": "play", "query": "never gonna"}]

    def test_play_omits_unset_flags(self, daemon):
        assert cli.run(parse("play", "x")) == 0
        assert daemon.requests == [{"cmd": "play", "query": "x"}]

    def test_play_volume(self, daemon):
        assert cli.run(parse("play", "x", "--volume", "50")) == 0
        assert daemon.requests == [{"cmd": "play", "query": "x", "volume": 50}]

    def test_play_starts_the_daemon(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            ipc,
            "ensure_daemon",
            lambda cookies=None, volume=None: calls.append(cookies),
            raising=False,
        )
        fake = FakeDaemon()
        monkeypatch.setattr(ipc, "send_request", fake.send, raising=False)
        monkeypatch.setattr(ipc, "send_play_request", fake.send_play, raising=False)
        assert cli.run(parse("play", "x")) == 0
        assert len(calls) == 1

    def test_pause(self, daemon, capsys):
        daemon.data = {"state": "paused", "track": STATUS["track"]}
        assert cli.run(parse("pause")) == 0
        assert daemon.requests == [{"cmd": "pause"}]
        out = capsys.readouterr().out
        assert "Paused" in out
        assert "Some Song" in out

    def test_transport_commands(self, daemon, capsys):
        for command in ("resume", "toggle", "next"):
            assert cli.run(parse(command)) == 0
            assert daemon.requests[-1] == {"cmd": command}
            assert "Some Song" in capsys.readouterr().out

    def test_nothing_playing(self, daemon, capsys):
        daemon.data = {"state": "stopped", "track": None}
        assert cli.run(parse("next")) == 0
        assert "Nothing is playing" in capsys.readouterr().out

    def test_stop(self, daemon, capsys):
        daemon.data = {"state": "stopped", "track": None}
        assert cli.run(parse("stop")) == 0
        assert daemon.requests == [{"cmd": "stop"}]
        assert "Stopped" in capsys.readouterr().out

    def test_queue_add_query(self, daemon, capsys):
        daemon.data = {
            "video_id": "abc",
            "title": "Some Song",
            "artists": ["Some Artist"],
        }
        assert cli.run(parse("queue", "add", "some", "song")) == 0
        assert daemon.requests == [{"cmd": "queue_add", "query": "some song"}]
        out = capsys.readouterr().out
        assert "Queued next" in out
        assert "Some Song" in out

    def test_queue_add_video_id(self, daemon, capsys):
        daemon.data = {"video_id": "vid", "title": "", "artists": []}
        assert cli.run(parse("queue", "add", "--video-id", "vid")) == 0
        assert daemon.requests == [{"cmd": "queue_add", "video_id": "vid"}]
        assert "Unknown" in capsys.readouterr().out

    def test_queue_add_rejects_double_target(self, daemon, capsys):
        assert cli.run(parse("queue", "add", "song", "--video-id", "vid")) == 2
        assert daemon.requests == []
        assert "not both" in capsys.readouterr().err

    def test_queue_add_rejects_no_target(self, daemon, capsys):
        assert cli.run(parse("queue", "add")) == 2
        assert daemon.requests == []
        assert "not both" in capsys.readouterr().err

    def test_queue_clear(self, daemon, capsys):
        daemon.data = {"cleared": 3}
        assert cli.run(parse("queue", "clear")) == 0
        assert daemon.requests == [{"cmd": "queue_clear"}]
        assert "3 tracks" in capsys.readouterr().out

    def test_queue_clear_one_track(self, daemon, capsys):
        daemon.data = {"cleared": 1}
        assert cli.run(parse("queue", "clear")) == 0
        assert "1 track dropped" in capsys.readouterr().out

    def test_queue_clear_json(self, daemon, capsys):
        daemon.data = {"cleared": 2}
        assert cli.run(parse("queue", "clear", "--json")) == 0
        assert json.loads(capsys.readouterr().out) == {"cleared": 2}

    def test_queue_clear_failure_is_reported(self, daemon):
        daemon.ok = False
        assert cli.run(parse("queue", "clear")) == 1

    def test_queue_clear_reports_auto_next_off(self, daemon, capsys):
        daemon.data = {"cleared": 0}
        assert cli.run(parse("queue", "clear")) == 0
        assert "Auto-next off" in capsys.readouterr().out

    def test_queue_clear_missing_count_defaults_to_zero(self, daemon, capsys):
        daemon.data = {}
        assert cli.run(parse("queue", "clear")) == 0
        assert "0 tracks" in capsys.readouterr().out

    def test_queue_still_lists(self, daemon, capsys):
        """The add subcommand must not break the bare listing command."""
        daemon.data = [STATUS["queue"][0]]
        assert cli.run(parse("queue")) == 0
        assert daemon.requests == [{"cmd": "queue"}]
        out = capsys.readouterr().out
        assert "Up next" in out
        assert "Next One" in out

    def test_seek_offset(self, daemon, capsys):
        daemon.data = {"position": 102.0}
        assert cli.run(parse("seek", "+5")) == 0
        assert daemon.requests == [{"cmd": "seek", "offset": 5.0}]
        assert "Position 1:42" in capsys.readouterr().out

    def test_seek_absolute(self, daemon):
        daemon.data = {"position": 90.0}
        assert cli.run(parse("seek", "90")) == 0
        assert daemon.requests == [{"cmd": "seek", "position": 90.0}]

    def test_volume_absolute(self, daemon, capsys):
        daemon.data = {"volume": 65}
        assert cli.run(parse("volume", "65")) == 0
        assert daemon.requests == [{"cmd": "volume", "level": 65}]
        assert "Volume 65" in capsys.readouterr().out

    def test_volume_relative(self, daemon):
        assert cli.run(parse("volume", "-5")) == 0
        assert daemon.requests == [{"cmd": "volume", "delta": -5}]

    def test_mute_toggle(self, daemon, capsys):
        daemon.data = {"muted": True}
        assert cli.run(parse("mute", "toggle")) == 0
        assert daemon.requests == [{"cmd": "mute", "state": "toggle"}]
        assert "Muted" in capsys.readouterr().out

    def test_loop_on(self, daemon, capsys):
        assert cli.run(parse("loop", "on")) == 0
        assert daemon.requests == [{"cmd": "loop", "state": "on"}]
        assert "Loop on" in capsys.readouterr().out

    def test_auto_next_off(self, daemon, capsys):
        assert cli.run(parse("auto-next", "off")) == 0
        assert daemon.requests == [{"cmd": "auto_next", "state": "off"}]
        assert "Auto-next off" in capsys.readouterr().out

    def test_status_human(self, daemon, capsys):
        assert cli.run(parse("status")) == 0
        assert daemon.requests == [{"cmd": "status"}]
        out = capsys.readouterr().out
        assert "Playing" in out
        assert "Some Song" in out
        assert "1:12 / 3:21" in out
        assert "volume 80" in out
        assert "auto-next on" in out
        assert "1 queued" in out

    def test_status_stopped(self, daemon, capsys):
        daemon.data = {"state": "stopped", "track": None, "volume": 80, "queue": []}
        assert cli.run(parse("status")) == 0
        out = capsys.readouterr().out
        assert "Nothing is playing" in out
        assert "volume 80" in out

    def test_status_json(self, daemon, capsys):
        assert cli.run(parse("status", "--json")) == 0
        assert json.loads(capsys.readouterr().out) == daemon.data

    def test_queue_human(self, daemon, capsys):
        daemon.data = STATUS["queue"]
        assert cli.run(parse("queue")) == 0
        assert daemon.requests == [{"cmd": "queue"}]
        out = capsys.readouterr().out
        assert "Up next — 1 tracks" in out
        assert "Next One" in out

    def test_queue_json(self, daemon, capsys):
        daemon.data = STATUS["queue"]
        assert cli.run(parse("queue", "--json")) == 0
        assert json.loads(capsys.readouterr().out) == STATUS["queue"]

    def test_error_response(self, daemon, capsys):
        daemon.ok = False
        daemon.error = "boom"
        assert cli.run(parse("status")) == 1
        assert "boom" in capsys.readouterr().err

    def test_download_sends_to_daemon(self, daemon, capsys):
        assert cli.run(parse("download", "dQw4w9WgXcQ")) == 0
        assert daemon.requests == [{"cmd": "download", "video_id": "dQw4w9WgXcQ"}]
        assert "Downloaded dQw4w9WgXcQ" in capsys.readouterr().out

    def test_download_error_response(self, daemon, capsys):
        daemon.ok = False
        daemon.error = "no streams found"
        assert cli.run(parse("download", "abc")) == 1
        assert "no streams found" in capsys.readouterr().err

    def test_download_not_running(self, monkeypatch, capsys):
        def dead(request, timeout=1200.0, on_progress=None):
            raise PlayerError("the daemon is not running")

        monkeypatch.setattr(
            ipc, "ensure_daemon", lambda cookies=None, volume=None: None, raising=False
        )
        monkeypatch.setattr(ipc, "send_play_request", dead)
        assert cli.run(parse("download", "abc")) == 1
        assert "not running" in capsys.readouterr().err

    def test_daemon_not_running(self, monkeypatch, capsys):
        def dead(request, timeout=30.0):
            raise PlayerError("the daemon is not running")

        monkeypatch.setattr(
            ipc, "ensure_daemon", lambda cookies=None, volume=None: None, raising=False
        )
        monkeypatch.setattr(ipc, "send_request", dead)
        assert cli.run(parse("status")) == 1
        assert "not running" in capsys.readouterr().err


class TestEnsureBeforeCommands:
    """Every daemon-backed command respawns the daemon before sending."""

    @pytest.mark.parametrize(
        "argv",
        [
            ("pause",),
            ("toggle",),
            ("next",),
            ("stop",),
            ("seek", "90"),
            ("volume", "65"),
            ("mute", "on"),
            ("loop", "off"),
            ("auto-next", "on"),
            ("status",),
            ("queue",),
        ],
    )
    def test_ensures_then_sends(self, monkeypatch, argv):
        fake = FakeDaemon()
        if argv[0] == "queue":
            fake.data = STATUS["queue"]
        calls = []
        monkeypatch.setattr(
            ipc,
            "ensure_daemon",
            lambda cookies=None, volume=None: calls.append(cookies),
            raising=False,
        )
        monkeypatch.setattr(ipc, "send_request", fake.send)
        assert cli.run(parse(*argv)) == 0
        assert len(calls) == 1

    def test_resume_ensures(self, monkeypatch):
        fake = FakeDaemon()
        calls = []
        monkeypatch.setattr(
            ipc,
            "ensure_daemon",
            lambda cookies=None, volume=None: calls.append(cookies),
            raising=False,
        )
        monkeypatch.setattr(ipc, "send_request", fake.send)
        assert cli.run(parse("resume")) == 0
        assert len(calls) == 1


class TestSearch:
    def test_human_table(self, fake_client, capsys):
        assert cli.run(parse("search", "a", "b", "--limit", "5")) == 0
        assert fake_client.search_calls == [("a b", 5, None)]
        out = capsys.readouterr().out
        assert "Some Song" in out
        assert "Title" in out

    def test_filter_passed_through(self, fake_client):
        assert cli.run(parse("search", "a", "--filter", "songs")) == 0
        assert fake_client.search_calls == [("a", 10, "songs")]

    def test_json_lines(self, fake_client, capsys):
        fake_client.results = [make_result("v1", "One"), make_result("v2", "Two")]
        assert cli.run(parse("search", "a", "--json")) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 2
        for line in lines:
            obj = json.loads(line)
            assert set(obj) == {
                "video_id",
                "title",
                "artists",
                "album",
                "duration",
                "type",
            }
        assert json.loads(lines[0])["title"] == "One"

    def test_no_results(self, fake_client, capsys):
        fake_client.results = []
        assert cli.run(parse("search", "a")) == 0
        assert "No results" in capsys.readouterr().out


class TestPlaylists:
    def test_list_human(self, fake_client, capsys):
        assert cli.run(parse("playlists", "list")) == 0
        out = capsys.readouterr().out
        assert "My Mix" in out
        assert "PL1" in out

    def test_list_json(self, fake_client, capsys):
        assert cli.run(parse("playlists", "list", "--json")) == 0
        obj = json.loads(capsys.readouterr().out.strip())
        assert obj == {"playlist_id": "PL1", "title": "My Mix", "track_count": "12"}

    def test_tracks_human(self, fake_client, capsys):
        assert cli.run(parse("playlists", "tracks", "PL1")) == 0
        assert fake_client.library.calls == [("tracks", "PL1")]
        assert "Track One" in capsys.readouterr().out

    def test_tracks_json(self, fake_client, capsys):
        assert cli.run(parse("playlists", "tracks", "PL1", "--json")) == 0
        obj = json.loads(capsys.readouterr().out.strip())
        assert set(obj) == {"video_id", "title", "artists", "duration"}
        assert obj["video_id"] == "t1"

    def test_tracks_accepts_list_number(self, fake_client, capsys):
        assert cli.run(parse("playlists", "tracks", "1")) == 0
        assert fake_client.library.calls == [("tracks", "PL1")]

    def test_play_accepts_list_number(self, daemon, fake_client):
        assert cli.run(parse("playlists", "play", "1", "--track", "2")) == 0
        assert daemon.requests == [
            {"cmd": "play", "playlist_id": "PL1", "playlist_index": 1}
        ]

    def test_play_accepts_explicit_id(self, daemon, fake_client):
        assert cli.run(parse("playlists", "play", "PLU1df")) == 0
        assert daemon.requests == [
            {"cmd": "play", "playlist_id": "PLU1df", "playlist_index": 0}
        ]

    def test_play_unknown_list_number(self, daemon, fake_client, capsys):
        assert cli.run(parse("playlists", "play", "2")) == 1
        assert daemon.requests == []
        assert "no playlist #2" in capsys.readouterr().err

    def test_create(self, fake_client, capsys):
        assert cli.run(parse("playlists", "create", "My Mix")) == 0
        assert fake_client.library.calls == [("create", "My Mix")]
        assert "Created playlist “My Mix” (PLNEW)" in capsys.readouterr().out

    def test_rename(self, fake_client, capsys):
        assert cli.run(parse("playlists", "rename", "PL1", "New Name")) == 0
        assert fake_client.library.calls == [("rename", "PL1", "New Name")]
        assert "Renamed playlist to “New Name”" in capsys.readouterr().out

    def test_add(self, fake_client, capsys):
        assert cli.run(parse("playlists", "add", "PL1", "v1", "v2")) == 0
        assert fake_client.library.calls == [("add", "PL1", ["v1", "v2"])]
        assert "Added 2 track(s) to playlist PL1" in capsys.readouterr().out

    def test_remove(self, fake_client, capsys):
        assert cli.run(parse("playlists", "remove", "PL1", "v1")) == 0
        assert fake_client.library.calls == [("remove", "PL1", "v1")]
        assert "Removed v1 from playlist PL1" in capsys.readouterr().out

    def test_remove_syncs_the_daemon_queue(self, fake_client, daemon, capsys):
        assert cli.run(parse("playlists", "remove", "PL1", "v1")) == 0
        assert {
            "cmd": "playlist_track_removed",
            "playlist_id": "PL1",
            "video_id": "v1",
        } in daemon.requests

    def test_remove_works_when_daemon_is_not_running(
        self, fake_client, monkeypatch, capsys
    ):
        def dead(request, timeout=30.0):
            raise PlayerError("the daemon is not running")

        monkeypatch.setattr(ipc, "send_request", dead)
        assert cli.run(parse("playlists", "remove", "PL1", "v1")) == 0
        assert fake_client.library.calls == [("remove", "PL1", "v1")]

    def test_requires_sign_in(self, fake_client, capsys):
        fake_client.library.authenticated = False
        assert cli.run(parse("playlists", "list")) == 1
        assert "music-cli login" in capsys.readouterr().err


class TestHistory:
    def seed(self):
        store = PlayHistoryStore()
        store.record(
            PlayedTrack(
                video_id="h1",
                title="Old Song",
                artists=("Old Artist",),
                duration=100.0,
            )
        )
        store.record(
            PlayedTrack(
                video_id="h2",
                title="New Song",
                artists=("New Artist",),
                duration=200.0,
            )
        )
        store.close()

    def test_human_table(self, capsys):
        self.seed()
        assert cli.run(parse("history")) == 0
        out = capsys.readouterr().out
        assert "New Song" in out
        assert "Old Song" in out

    def test_limit(self, capsys):
        self.seed()
        assert cli.run(parse("history", "--limit", "1")) == 0
        out = capsys.readouterr().out
        assert "New Song" in out
        assert "Old Song" not in out

    def test_json(self, capsys):
        self.seed()
        assert cli.run(parse("history", "--json")) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        assert first["video_id"] == "h2"
        assert first["played"] == 1
        assert set(first) == {"video_id", "title", "artists", "duration", "played"}

    def test_empty(self, capsys):
        assert cli.run(parse("history")) == 0
        assert "No history" in capsys.readouterr().out


class TestDownloads:
    def seed(self):
        from music_cli.storage.state import DownloadsStore

        store = DownloadsStore()
        store.record("d1", "Old Download", ("Artist A",), 100.0)
        store.record("d2", "New Download", ("Artist B",), 200.0)
        store.close()

    def test_human_table(self, capsys):
        self.seed()
        assert cli.run(parse("playlists", "downloaded")) == 0
        out = capsys.readouterr().out
        assert "New Download" in out
        assert "Old Download" in out

    def test_json(self, capsys):
        self.seed()
        assert cli.run(parse("playlists", "downloaded", "--json")) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        first = json.loads(lines[0])
        assert first["video_id"] == "d2"
        assert set(first) == {"video_id", "title", "artists", "duration"}

    def test_empty(self, capsys):
        assert cli.run(parse("playlists", "downloaded")) == 0
        assert "No downloads yet" in capsys.readouterr().out


APP_ID = "123456789012345678"
RPC_CONNECTED = {
    "enabled": True,
    "application_id": APP_ID,
    "connected": True,
    "error": None,
}
RPC_DISABLED = {
    "enabled": False,
    "application_id": APP_ID,
    "connected": False,
    "error": None,
}

LYRICS = Lyrics(
    synced=[(0.0, "line one"), (60.0, "line two"), (120.0, "line three")],
    plain=None,
)


class TestLyrics:
    @pytest.fixture
    def fetched(self, monkeypatch):
        """Replace the lrclib call; records the arguments it receives."""
        calls = []

        def fake_fetch(title, artists, duration):
            calls.append((title, artists, duration))
            return LYRICS

        monkeypatch.setattr(cli, "fetch_lyrics", fake_fetch)
        return calls

    def test_current_track_renders_lines(self, daemon, fetched, capsys):
        assert cli.run(parse("lyrics")) == 0
        assert fetched == [("Some Song", ("Some Artist",), 201.0)]
        out = capsys.readouterr().out
        assert "Some Song" in out
        assert "line one" in out
        assert "line two" in out
        assert "line three" in out

    def test_current_track_highlight_uses_position(self, daemon, fetched, capsys):
        assert cli.run(parse("lyrics", "--json")) == 0
        obj = json.loads(capsys.readouterr().out)
        assert obj["active_line"] == 1  # line two (starts at 60s) is live

    def test_current_track_duration_passed_through(self, daemon, fetched):
        daemon.data["track"] = {**STATUS["track"], "duration": 95.0}
        assert cli.run(parse("lyrics")) == 0
        assert fetched[0][2] == 95.0

    def test_nothing_playing(self, daemon, fetched, capsys):
        daemon.data["track"] = None
        daemon.data["state"] = "stopped"
        assert cli.run(parse("lyrics")) == 1
        assert "nothing is playing" in capsys.readouterr().err
        assert fetched == []

    def test_query_takes_top_result(self, fake_client, fetched, capsys):
        assert cli.run(parse("lyrics", "some", "query")) == 0
        assert fake_client.search_calls == [("some query", 1, "songs")]
        assert fetched == [("Some Song", ("Some Artist",), 201.0)]

    def test_query_no_results(self, fake_client, fetched, capsys):
        fake_client.results = []
        assert cli.run(parse("lyrics", "some", "query")) == 0
        assert "No results" in capsys.readouterr().out
        assert fetched == []

    def test_plain_only(self, daemon, monkeypatch, capsys):
        monkeypatch.setattr(
            cli, "fetch_lyrics", lambda *a: Lyrics(synced=[], plain="plain words")
        )
        assert cli.run(parse("lyrics")) == 0
        assert "plain words" in capsys.readouterr().out

    def test_no_lyrics_at_all(self, daemon, monkeypatch, capsys):
        monkeypatch.setattr(
            cli, "fetch_lyrics", lambda *a: Lyrics(synced=[], plain=None)
        )
        assert cli.run(parse("lyrics")) == 0
        assert "No lyrics found" in capsys.readouterr().out

    def test_json_output(self, daemon, fetched, capsys):
        assert cli.run(parse("lyrics", "--json")) == 0
        out = capsys.readouterr().out.strip()
        obj = json.loads(out)
        assert obj["title"] == "Some Song"
        assert obj["artists"] == ["Some Artist"]
        assert obj["duration"] == 201.0
        assert obj["synced"] == [
            [0.0, "line one"],
            [60.0, "line two"],
            [120.0, "line three"],
        ]
        assert obj["plain"] is None

    def test_empty_query_uses_current_track(self, daemon, fetched):
        assert cli.run(parse("lyrics")) == 0
        assert fetched[0][0] == "Some Song"


class TestRpc:
    def seed(self, *, enabled=False):
        store = SettingsStore()
        store.set(SETTING_DISCORD_RPC_APP_ID, APP_ID)
        if enabled:
            store.set(SETTING_DISCORD_RPC, True)
        store.close()

    def read(self):
        store = SettingsStore()
        try:
            return (
                store.get_bool(SETTING_DISCORD_RPC),
                store.get(SETTING_DISCORD_RPC_APP_ID),
            )
        finally:
            store.close()

    def test_setup_rejects_non_numeric_id(self, daemon, capsys):
        assert cli.run(parse("rpc", "setup", "not-an-id")) == 2
        assert daemon.requests == []
        assert "numeric Client ID" in capsys.readouterr().err

    def test_setup_rejects_a_short_id(self, daemon, capsys):
        assert cli.run(parse("rpc", "setup", "12345")) == 2
        assert daemon.requests == []
        assert "numeric Client ID" in capsys.readouterr().err

    def test_setup_saves_without_enabling(self, daemon, capsys):
        assert cli.run(parse("rpc", "setup", APP_ID)) == 0

        assert daemon.requests == []
        assert self.read() == (False, APP_ID)
        assert "rpc toggle" in capsys.readouterr().out

    def test_setup_reloads_a_running_daemon(self, daemon, capsys):
        self.seed(enabled=True)
        daemon.data = RPC_CONNECTED

        assert cli.run(parse("rpc", "setup", APP_ID)) == 0

        assert daemon.requests == [{"cmd": "rpc_reload"}]
        assert self.read() == (True, APP_ID)
        assert "connected to Discord" in capsys.readouterr().out

    def test_setup_reports_a_daemon_that_cannot_connect(self, daemon, capsys):
        self.seed(enabled=True)
        daemon.data = {
            "enabled": True,
            "application_id": APP_ID,
            "connected": False,
            "error": "Could not find Discord",
        }

        assert cli.run(parse("rpc", "setup", APP_ID)) == 0

        out = " ".join(capsys.readouterr().out.split())
        assert "not connected" in out
        assert "Could not find Discord" in out

    def test_toggle_requires_an_application_id(self, daemon, capsys):
        assert cli.run(parse("rpc", "toggle")) == 1
        assert daemon.requests == []
        assert "rpc setup" in capsys.readouterr().err

    def test_toggle_enables_and_reloads(self, daemon, capsys):
        self.seed()
        daemon.data = RPC_CONNECTED

        assert cli.run(parse("rpc", "toggle")) == 0

        assert daemon.requests == [{"cmd": "rpc_reload"}]
        assert self.read() == (True, APP_ID)
        assert "connected to Discord" in capsys.readouterr().out

    def test_toggle_disables(self, daemon, capsys):
        self.seed(enabled=True)
        daemon.data = RPC_DISABLED

        assert cli.run(parse("rpc", "toggle")) == 0

        assert daemon.requests == [{"cmd": "rpc_reload"}]
        assert self.read() == (False, APP_ID)
        assert "Discord RPC off" in capsys.readouterr().out

    def test_toggle_without_a_running_daemon(self, monkeypatch, capsys):
        self.seed()

        def dead(*args, **kwargs):
            raise PlayerError("the daemon is not running")

        monkeypatch.setattr(ipc, "send_request", dead, raising=False)

        assert cli.run(parse("rpc", "toggle")) == 0

        assert self.read() == (True, APP_ID)
        assert "when the player starts" in capsys.readouterr().out


class TestAutoNextV2Commands:
    def seed_enabled(self, enabled):
        store = SettingsStore()
        store.set(SETTING_AUTO_NEXT_V2, enabled)
        store.close()

    def enabled(self):
        store = SettingsStore()
        try:
            return store.get_bool(SETTING_AUTO_NEXT_V2, False)
        finally:
            store.close()

    def patch_enable_seams(self, monkeypatch, downloads):
        monkeypatch.setattr(
            "music_cli.auto_next_v2.model.missing_auto_next_v2_dependencies", lambda: []
        )
        monkeypatch.setattr(
            "music_cli.auto_next_v2.model.ensure_model_downloaded",
            lambda: downloads.append(True),
        )
        monkeypatch.setattr(
            cli,
            "_reload_auto_next_v2",
            lambda: {
                "enabled": True,
                "model_ready": True,
                "indexed": 0,
                "auto_next": False,
            },
        )

    def test_grammar(self):
        assert parse("auto-next-v2", "enable").auto_next_v2_command == "enable"
        assert parse("auto-next-v2", "enable", "--yes").yes is True
        args = parse("auto-next-v2", "disable", "--purge", "--yes")
        assert args.purge is True and args.yes is True
        assert parse("auto-next-v2", "status", "--json").json is True
        assert parse("like").video_id is None
        assert parse("dislike", "--video-id", "v1").video_id == "v1"
        assert parse("rec-good").video_id is None
        assert parse("rec-bad", "--video-id", "v2").video_id == "v2"

    def test_enable_aborted_at_prompt_downloads_and_flips_nothing(
        self, monkeypatch, capsys
    ):
        downloads = []
        self.patch_enable_seams(monkeypatch, downloads)
        monkeypatch.setattr("builtins.input", lambda prompt="": "n")
        assert cli.run(parse("auto-next-v2", "enable")) == 1
        assert downloads == []
        assert self.enabled() is False
        assert "600 MB" in capsys.readouterr().out

    def test_enable_yes_skips_prompt_downloads_and_flips(self, monkeypatch, capsys):
        downloads = []
        self.patch_enable_seams(monkeypatch, downloads)
        assert cli.run(parse("auto-next-v2", "enable", "--yes")) == 0
        assert downloads == [True]
        assert self.enabled() is True
        out = capsys.readouterr().out
        assert "Auto-next v2 on" in out
        assert "cached tracks are being indexed in the background" in out

    def test_enable_without_daemon_says_background_on_next_start(
        self, monkeypatch, capsys
    ):
        downloads = []
        self.patch_enable_seams(monkeypatch, downloads)
        monkeypatch.setattr(cli, "_reload_auto_next_v2", lambda: None)
        assert cli.run(parse("auto-next-v2", "enable", "--yes")) == 0
        assert downloads == [True]
        assert self.enabled() is True
        out = " ".join(capsys.readouterr().out.split())  # rich wraps long lines
        assert "it will apply when the player next starts" in out
        assert "cached tracks will be indexed in the background" in out

    def test_enable_missing_extras_hints_and_downloads_nothing(
        self, monkeypatch, capsys
    ):
        downloads = []
        self.patch_enable_seams(monkeypatch, downloads)
        monkeypatch.setattr(
            "music_cli.auto_next_v2.model.missing_auto_next_v2_dependencies",
            lambda: ["torch"],
        )
        assert cli.run(parse("auto-next-v2", "enable", "--yes")) == 1
        assert downloads == []
        assert self.enabled() is False
        assert "music-cli[auto-next-v2]" in capsys.readouterr().err

    def test_enable_download_failure_leaves_setting_off(self, monkeypatch, capsys):
        downloads = []

        def boom():
            downloads.append(True)
            raise RuntimeError("network down")

        self.patch_enable_seams(monkeypatch, downloads)
        monkeypatch.setattr(
            "music_cli.auto_next_v2.model.ensure_model_downloaded", boom
        )
        assert cli.run(parse("auto-next-v2", "enable", "--yes")) == 1
        assert downloads == [True]
        assert self.enabled() is False
        assert "network down" in capsys.readouterr().err

    def test_disable_keeps_model_and_data(self, monkeypatch, tmp_path, capsys):
        from music_cli.auto_next_v2.store import AutoNextV2Store

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        monkeypatch.setattr("music_cli.auto_next_v2.model.model_dir", lambda: model_dir)
        monkeypatch.setattr(cli, "_reload_auto_next_v2", lambda: None)
        self.seed_enabled(True)
        store = AutoNextV2Store()
        store.upsert_embedding("v1", "fake", [1.0])
        store.close()

        assert cli.run(parse("auto-next-v2", "disable")) == 0
        assert self.enabled() is False
        assert model_dir.exists()
        store = AutoNextV2Store()
        try:
            assert store.embedding_count() == 1
        finally:
            store.close()
        assert "Auto-next v2 off" in capsys.readouterr().out

    def test_disable_purge_deletes_model_and_rows(self, monkeypatch, tmp_path, capsys):
        from music_cli.auto_next_v2.store import AutoNextV2Store

        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")
        monkeypatch.setattr("music_cli.auto_next_v2.model.model_dir", lambda: model_dir)
        monkeypatch.setattr(cli, "_reload_auto_next_v2", lambda: None)
        self.seed_enabled(True)
        store = AutoNextV2Store()
        store.upsert_embedding("v1", "fake", [1.0])
        store.record_feedback("v1", "like")
        store.close()

        assert cli.run(parse("auto-next-v2", "disable", "--purge", "--yes")) == 0
        assert self.enabled() is False
        assert not model_dir.exists()
        store = AutoNextV2Store()
        try:
            assert store.embedding_count() == 0
            assert store.feedback_events() == []
        finally:
            store.close()
        assert "deleted" in capsys.readouterr().out

    def test_status_json(self, monkeypatch, capsys):
        from music_cli.auto_next_v2.model import MODEL_KEY
        from music_cli.auto_next_v2.store import AutoNextV2Store

        monkeypatch.setattr(
            "music_cli.auto_next_v2.model.model_is_downloaded", lambda: True
        )
        self.seed_enabled(True)
        store = AutoNextV2Store()
        store.upsert_embedding("v1", MODEL_KEY, [1.0])
        # Embeddings under an old/different model key do not count.
        store.upsert_embedding("v-old", "fake", [1.0])
        store.record_feedback("v1", "like")
        store.record_feedback("v2", "dislike")
        store.close()

        assert cli.run(parse("auto-next-v2", "status", "--json")) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["enabled"] is True
        assert data["model_downloaded"] is True
        assert data["indexed_tracks"] == 1
        assert data["likes"] == 1
        assert data["dislikes"] == 1

    def test_like_sends_feedback_for_current_track(self, daemon, capsys):
        daemon.data = {
            "video_id": "abc",
            "rating": "like",
            "auto_next_v2_enabled": True,
        }
        assert cli.run(parse("like")) == 0
        assert daemon.requests == [{"cmd": "feedback", "kind": "like"}]
        assert "Liked abc" in capsys.readouterr().out

    def test_dislike_with_video_id_and_off_hint(self, daemon, capsys):
        daemon.data = {
            "video_id": "v9",
            "rating": "dislike",
            "auto_next_v2_enabled": False,
        }
        assert cli.run(parse("dislike", "--video-id", "v9")) == 0
        assert daemon.requests == [
            {"cmd": "feedback", "kind": "dislike", "video_id": "v9"}
        ]
        out = capsys.readouterr().out
        assert "Disliked v9" in out
        assert "auto-next-v2 enable" in out

    def test_rec_good_reports_recommendation_quality(self, daemon, capsys):
        daemon.data = {
            "video_id": "abc",
            "rating": None,
            "recommendation": "rec_good",
            "auto_next_v2_enabled": True,
        }
        assert cli.run(parse("rec-good")) == 0
        assert daemon.requests == [{"cmd": "feedback", "kind": "rec_good"}]
        assert "Recommendation marked good" in capsys.readouterr().out

    def test_settings_line_shows_auto_next_v2_only_when_on(self):
        base = {
            "volume": 80,
            "muted": False,
            "loop": False,
            "auto_next": True,
            "queue": [],
        }
        assert "auto-next-v2" not in cli._settings_line(base)
        assert "auto-next on" in cli._settings_line(base)
        v2_line = cli._settings_line({**base, "auto_next_v2": True})
        assert "auto-next-v2 on" in v2_line
        # v2 replaces classic in the human line: never both at once.
        assert "auto-next on" not in v2_line
        assert v2_line.count("auto-next") == 1
        # ...even when the classic switch underneath is off (v2 alone
        # still auto-advances, so the line must not claim auto-next off).
        v2_only_line = cli._settings_line(
            {**base, "auto_next": False, "auto_next_v2": True}
        )
        assert "auto-next-v2 on" in v2_only_line
        assert "auto-next off" not in v2_only_line
