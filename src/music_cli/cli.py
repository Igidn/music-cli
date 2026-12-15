"""Command-line interface: transport control over IPC plus stateless queries.

Playback commands talk to the background daemon (see ``ipc.py``); ``play``
starts it on demand. Search, playlist management and history run directly
against the API or the local database and need no daemon.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from music_cli import build_client

from . import ipc
from .core.errors import PlayerError
from .storage.state import (
    SETTING_AUTO_NEXT_V2,
    SETTING_DISCORD_RPC,
    SETTING_DISCORD_RPC_APP_ID,
    PlayHistoryStore,
    SettingsStore,
)
from .yt.lyrics import fetch_lyrics
from .yt.search import format_duration

_console = Console()
_errors = Console(stderr=True)

STATES = ("on", "off", "toggle")
SEARCH_FILTERS = ("songs", "videos", "albums", "artists", "playlists")


def register_subcommands(subparsers: argparse._SubParsersAction) -> None:
    """Attach every CLI command to the given argparse subparsers."""
    play = subparsers.add_parser("play", help="play a query, video or playlist")
    target = play.add_mutually_exclusive_group(required=True)
    target.add_argument("query", nargs="?", help="search query to play")
    target.add_argument("--video-id", metavar="ID", help="play this video id")
    target.add_argument("--playlist", metavar="ID", help="play this playlist")
    play.add_argument("--loop", action="store_true", help="loop the track")
    play.add_argument(
        "--no-auto-next",
        dest="auto_next",
        action="store_false",
        default=None,
        help="stop after this track",
    )
    play.add_argument(
        "--volume",
        dest="play_volume",
        type=int,
        metavar="N",
        default=None,
        help="set the volume (0-100) for this playback",
    )

    for name, help_text in (
        ("pause", "pause playback"),
        ("resume", "resume a paused track, or replay the last track when idle"),
        ("toggle", "toggle play/pause"),
        ("next", "skip to the next queued track"),
        ("stop", "stop playback"),
    ):
        subparsers.add_parser(name, help=help_text)

    download = subparsers.add_parser(
        "download", help="download a track for offline listening"
    )
    download.add_argument(
        "video_id",
        nargs="?",
        metavar="TRACK_ID",
        help="the video id of the track to download (default: currently playing track)",
    )

    seek = subparsers.add_parser("seek", help="seek within the current track")
    seek.add_argument(
        "value",
        metavar="VALUE",
        type=_seek_value,
        help="+N seconds forward, -N back, N absolute",
    )

    volume = subparsers.add_parser("volume", help="set or adjust the volume")
    volume.add_argument(
        "value",
        metavar="VALUE",
        type=_volume_value,
        help="N absolute (0-100), +N/-N relative",
    )

    for name, help_text in (
        ("mute", "mute or unmute"),
        ("loop", "turn loop on or off (default: toggle)"),
        ("auto-next", "turn auto-next on or off (default: toggle)"),
    ):
        state_parser = subparsers.add_parser(name, help=help_text)
        state_parser.add_argument("state", choices=STATES, nargs="?", default="toggle")

    _add_json(subparsers.add_parser("status", help="show what is playing"))
    queue = subparsers.add_parser(
        "queue", help="show the up-next queue, add to it, or clear it"
    )
    _add_json(queue)
    queue_commands = queue.add_subparsers(dest="queue_command")
    queue_add = queue_commands.add_parser("add", help="queue a track to play next")
    queue_add.add_argument(
        "query", nargs="*", metavar="QUERY", help="search terms for the track"
    )
    queue_add.add_argument(
        "--video-id", metavar="ID", help="video id of the track to queue"
    )
    _add_json(queue_add)
    queue_clear = queue_commands.add_parser("clear", help="clear the up-next queue")
    _add_json(queue_clear)

    search = subparsers.add_parser("search", help="search YouTube Music")
    search.add_argument("query", nargs="+", help="search terms")
    search.add_argument(
        "--limit", type=int, default=10, metavar="N", help="max results (default: 10)"
    )
    search.add_argument(
        "--filter",
        choices=SEARCH_FILTERS,
        default=None,
        help="restrict to one result type",
    )
    _add_json(search)

    playlists = subparsers.add_parser("playlists", help="manage your library playlists")
    commands = playlists.add_subparsers(dest="playlists_command", required=True)
    _add_json(commands.add_parser("list", help="list your playlists"))
    tracks = commands.add_parser("tracks", help="list a playlist's tracks")
    tracks.add_argument(
        "id", metavar="ID|#", help="playlist id, or # from 'playlists list'"
    )
    _add_json(tracks)
    create = commands.add_parser("create", help="create a playlist")
    create.add_argument("name", metavar="NAME")
    rename = commands.add_parser("rename", help="rename a playlist")
    rename.add_argument(
        "id", metavar="ID|#", help="playlist id, or # from 'playlists list'"
    )
    rename.add_argument("name", metavar="NAME")
    add = commands.add_parser("add", help="add tracks to a playlist")
    add.add_argument(
        "id", metavar="ID|#", help="playlist id, or # from 'playlists list'"
    )
    add.add_argument("video_ids", nargs="+", metavar="VIDEO_ID")
    remove = commands.add_parser("remove", help="remove a track from a playlist")
    remove.add_argument(
        "id", metavar="ID|#", help="playlist id, or # from 'playlists list'"
    )
    remove.add_argument("video_id", metavar="VIDEO_ID")
    play = commands.add_parser("play", help="play a playlist, optionally from a track")
    play.add_argument(
        "id", metavar="ID|#", help="playlist id, or # from 'playlists list'"
    )
    play.add_argument(
        "--track",
        type=int,
        default=1,
        metavar="N",
        help="start from this track, 1-based in list order (default: 1)",
    )
    downloaded = commands.add_parser(
        "downloaded", help="list tracks you downloaded for offline listening"
    )
    _add_json(downloaded)

    history = subparsers.add_parser("history", help="show recently played tracks")
    history.add_argument(
        "--limit", type=int, default=15, metavar="N", help="max entries (default: 15)"
    )
    _add_json(history)

    lyrics = subparsers.add_parser(
        "lyrics", help="print a track's lyrics (current track, or a search query)"
    )
    lyrics.add_argument(
        "query",
        nargs="*",
        metavar="QUERY",
        help="search terms; omit to use the currently playing track",
    )
    _add_json(lyrics)

    rpc = subparsers.add_parser("rpc", help="control Discord Rich Presence")
    rpc_commands = rpc.add_subparsers(dest="rpc_command", required=True)
    rpc_setup = rpc_commands.add_parser(
        "setup", help="set the Discord application id used for Rich Presence"
    )
    rpc_setup.add_argument(
        "application_id",
        metavar="APPLICATION_ID",
        help="the numeric Client ID from discord.com/developers/applications",
    )
    rpc_commands.add_parser("toggle", help="turn Discord Rich Presence on or off")

    auto_next_v2 = subparsers.add_parser(
        "auto-next-v2", help="control auto-next-v2 (embedding-based auto-next)"
    )
    auto_next_v2_commands = auto_next_v2.add_subparsers(
        dest="auto_next_v2_command", required=True
    )
    auto_next_v2_enable = auto_next_v2_commands.add_parser(
        "enable", help="download the model and turn auto-next-v2 on"
    )
    auto_next_v2_enable.add_argument(
        "--yes",
        action="store_true",
        help="skip the compute-warning confirmation prompt",
    )
    auto_next_v2_disable = auto_next_v2_commands.add_parser(
        "disable", help="turn auto-next-v2 off (keeps model and data)"
    )
    auto_next_v2_disable.add_argument(
        "--purge",
        action="store_true",
        help="also delete the downloaded model, embeddings and feedback",
    )
    auto_next_v2_disable.add_argument(
        "--yes",
        action="store_true",
        help="skip the purge confirmation prompt",
    )
    _add_json(
        auto_next_v2_commands.add_parser("status", help="show auto-next-v2 state")
    )

    for name, help_text in (
        ("like", "like the current track (or --video-id)"),
        ("dislike", "dislike the current track (or --video-id)"),
    ):
        feedback_parser = subparsers.add_parser(name, help=help_text)
        feedback_parser.add_argument(
            "--video-id",
            metavar="ID",
            default=None,
            help="track to rate (default: currently playing track)",
        )


def run(args: argparse.Namespace) -> int:
    """Dispatch the parsed command; returns the process exit code."""
    handler = _DISPATCH.get(args.command)
    if handler is None:
        _errors.print(f"music-cli: unknown command {args.command!r}", style="bold red")
        return 1
    try:
        return handler(args)
    except PlayerError as error:
        _errors.print(f"music-cli: {error}", style="bold red")
        return 1


def _ensure_daemon(args: argparse.Namespace) -> None:
    """Ensure the background daemon is up, spawning it if it idle-exited."""
    ipc.ensure_daemon(getattr(args, "cookies", None), getattr(args, "volume", None))


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", help="print machine-readable JSON"
    )


def _seek_value(text: str) -> tuple[str, float]:
    """Parse a seek argument: +N/-N relative seconds, N absolute."""
    try:
        number = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid seek value: {text!r}") from error
    if text.startswith(("+", "-")):
        return ("offset", number)
    return ("position", number)


def _volume_value(text: str) -> tuple[str, int]:
    """Parse a volume argument: +N/-N relative, N absolute."""
    try:
        number = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid volume: {text!r}") from error
    if text.startswith(("+", "-")):
        return ("delta", number)
    return ("level", number)


def _send(
    args: argparse.Namespace, request: dict[str, Any], timeout: float = 30.0
) -> Any | None:
    """Send ``request`` to the daemon; print the error and return None on failure."""
    response = ipc.send_request(request, timeout=timeout)
    if not response.get("ok"):
        error = response.get("error", "unknown error")
        _errors.print(f"music-cli: {error}", style="bold red")
        return None
    return response.get("data")


def _print_json(value: Any) -> None:
    sys.stdout.buffer.write(
        json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n"
    )


def _onoff(value: Any) -> str:
    return "on" if value else "off"


def _track_line(data: dict[str, Any]) -> Text | str:
    """The one-line 'now playing' confirmation shared by transport commands."""
    track = data.get("track")
    if not track:
        return "Nothing is playing"
    word = "Playing" if data.get("state") == "playing" else "Paused"
    line = Text()
    line.append(word, style="bold green")
    line.append(f"  {track.get('title') or 'Unknown'}", style="bold")
    artists = ", ".join(track.get("artists") or [])
    if artists:
        line.append(f" — {artists}", style="dim")
    if "duration" in data:
        duration = format_duration(data.get("duration")) or "--:--"
        line.append(f" ({duration})", style="dim")
    return line


def _settings_line(data: dict[str, Any]) -> str:
    queue = data.get("queue")
    queued = len(queue) if isinstance(queue, list) else queue or 0
    # Auto-next-v2 replaces classic auto-next in the human status line:
    # showing both ("auto-next on · auto-next-v2 on") is confusing and takes
    # space. The classic segment is only shown when v2 is off; the JSON
    # status still carries both fields untouched.
    if data.get("auto_next_v2"):
        auto_next_segment = "auto-next-v2 on"
    else:
        auto_next_segment = f"auto-next {_onoff(data.get('auto_next'))}"
    line = (
        f"volume {data.get('volume', '?')}"
        f" · muted {_onoff(data.get('muted'))}"
        f" · loop {_onoff(data.get('loop'))}"
        f" · {auto_next_segment}"
    )
    return f"{line} · {queued} queued"


def _cmd_play(args: argparse.Namespace) -> int:
    request: dict[str, Any] = {"cmd": "play"}
    if args.query is not None:
        request["query"] = args.query
    elif args.video_id is not None:
        request["video_id"] = args.video_id
    else:
        request["playlist_id"] = args.playlist
    if args.loop:
        request["loop"] = True
    if args.auto_next is not None:
        request["auto_next"] = args.auto_next
    if args.play_volume is not None:
        request["volume"] = args.play_volume
    _ensure_daemon(args)
    # Stream resolution and a possible download happen asynchronously in the
    # daemon; the IPC streams progress back so the client stays alive through
    # a slow download and reports it live instead of blocking on a silent socket.
    try:
        with _console.status("Resolving stream…", spinner="dots") as status:
            response = ipc.send_play_request(
                request,
                on_progress=lambda pct: status.update(
                    "Downloading…" if pct is None else f"Downloading… {pct:.0f}%"
                ),
            )
    except PlayerError as error:
        _errors.print(f"music-cli: {error}", style="bold red")
        return 1
    if not response.get("ok"):
        _errors.print(
            f"music-cli: {response.get('error', 'unknown error')}", style="bold red"
        )
        return 1
    _console.print(_track_line(response.get("data")))
    return 0


def _cmd_resume(args: argparse.Namespace) -> int:
    """resume a paused track, or start the daemon and replay the last track."""
    _ensure_daemon(args)
    # resume may fall back to replaying the last track, which re-resolves its stream.
    with _console.status("Resolving stream…", spinner="dots"):
        data = _send(args, {"cmd": "resume"})
    if data is None:
        return 1
    _console.print(_track_line(data))
    return 0


def _cmd_transport(args: argparse.Namespace) -> int:
    """pause/toggle: confirm with the resulting now-playing line."""
    _ensure_daemon(args)
    data = _send(args, {"cmd": args.command})
    if data is None:
        return 1
    _console.print(_track_line(data))
    return 0


def _cmd_next(args: argparse.Namespace) -> int:
    """next: skip to the next queued track, resolving its stream first."""
    _ensure_daemon(args)
    with _console.status("Resolving next track…", spinner="dots"):
        data = _send(args, {"cmd": "next"})
    if data is None:
        return 1
    _console.print(_track_line(data))
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    """stop: halt playback but leave the daemon alive to idle-exit."""
    _ensure_daemon(args)
    if _send(args, {"cmd": "stop"}) is None:
        return 1
    _console.print("Stopped")
    return 0


def _cmd_seek(args: argparse.Namespace) -> int:
    key, number = args.value
    _ensure_daemon(args)
    data = _send(args, {"cmd": "seek", key: number})
    if data is None:
        return 1
    position = format_duration((data or {}).get("position")) or "--:--"
    _console.print(f"Position {position}")
    return 0


def _cmd_volume(args: argparse.Namespace) -> int:
    key, number = args.value
    _ensure_daemon(args)
    data = _send(args, {"cmd": "volume", key: number})
    if data is None:
        return 1
    _console.print(f"Volume {(data or {}).get('volume', '?')}")
    return 0


_STATE_LABELS = {
    "mute": ("muted", "Muted", "Unmuted", "Mute"),
    "loop": ("loop", "Loop on", "Loop off", "Loop"),
    "auto-next": ("auto_next", "Auto-next on", "Auto-next off", "Auto-next"),
}


def _cmd_state(args: argparse.Namespace) -> int:
    key, on_label, off_label, name = _STATE_LABELS[args.command]
    cmd = "auto_next" if args.command == "auto-next" else args.command
    _ensure_daemon(args)
    data = _send(args, {"cmd": cmd, "state": args.state})
    if data is None:
        return 1
    on: bool | None
    if args.state != "toggle":
        on = args.state == "on"
    elif isinstance(data, dict) and isinstance(data.get(key), bool):
        on = data[key]
    elif isinstance(data, bool):
        on = data
    else:
        on = None
    _console.print(
        (on_label if on else off_label) if on is not None else f"{name} toggled"
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    _ensure_daemon(args)
    data = _send(args, {"cmd": "status"})
    if data is None:
        return 1
    if args.json:
        _print_json(data)
        return 0
    if data.get("state") == "stopped" or not data.get("track"):
        _console.print("Nothing is playing")
    else:
        line = _track_line(data)
        position = format_duration(data.get("position")) or "--:--"
        duration = format_duration(data.get("duration")) or "--:--"
        line.append(f"  {position} / {duration}", style="dim")
        _console.print(line)
    _console.print(_settings_line(data), style="dim")
    return 0


def _cmd_queue(args: argparse.Namespace) -> int:
    _ensure_daemon(args)
    if getattr(args, "queue_command", None) == "add":
        return _cmd_queue_add(args)
    if getattr(args, "queue_command", None) == "clear":
        return _cmd_queue_clear(args)
    tracks = _send(args, {"cmd": "queue"})
    if tracks is None:
        return 1
    if args.json:
        _print_json(tracks)
        return 0
    _console.print(f"Up next — {len(tracks)} tracks")
    for index, track in enumerate(tracks, 1):
        line = Text()
        line.append(f"{index:>2} ", style="dim")
        line.append(track.get("title") or "Unknown", style="bold")
        artists = ", ".join(track.get("artists") or [])
        duration = format_duration(track.get("duration")) or "--:--"
        line.append(f" — {artists} ({duration})", style="dim")
        score = track.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            line.append(f"  v2 {score:.2f}", style="dim")
        _console.print(line)
    return 0


def _cmd_queue_add(args: argparse.Namespace) -> int:
    """Send one queue_add and confirm the track that will play next."""
    if bool(args.query) == bool(args.video_id):
        _errors.print(
            "music-cli: queue add needs a query or --video-id, not both",
            style="bold red",
        )
        return 2
    request: dict[str, Any] = {"cmd": "queue_add"}
    if args.query:
        request["query"] = " ".join(args.query)
    else:
        request["video_id"] = args.video_id
    entry = _send(args, request)
    if entry is None:
        return 1
    if args.json:
        _print_json(entry)
        return 0
    line = Text()
    line.append("Queued next", style="bold green")
    line.append(f"  {entry.get('title') or 'Unknown'}", style="bold")
    artists = ", ".join(entry.get("artists") or [])
    if artists:
        line.append(f" — {artists}", style="dim")
    _console.print(line)
    return 0


def _cmd_queue_clear(args: argparse.Namespace) -> int:
    """Empty the up-next queue; the current track keeps playing."""
    data = _send(args, {"cmd": "queue_clear"})
    if data is None:
        return 1
    cleared = (data or {}).get("cleared", 0)
    if args.json:
        _print_json({"cleared": cleared})
        return 0
    _console.print(
        f"Queue cleared — {cleared} track{'s' if cleared != 1 else ''} dropped"
    )
    _console.print("Auto-next off — nothing plays after this track", style="dim")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    client = build_client(args)
    results = client.search(" ".join(args.query), limit=args.limit, filter=args.filter)
    if args.json:
        for result in results:
            _print_json(
                {
                    "video_id": result.video_id,
                    "title": result.title,
                    "artists": result.artists,
                    "album": result.album,
                    "duration": result.duration,
                    "type": result.result_type,
                }
            )
        return 0
    if not results:
        _console.print("No results")
        return 0
    table = Table()
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", style="bold")
    table.add_column("Artists")
    table.add_column("Album")
    table.add_column("Time")
    table.add_column("Type")
    table.add_column("Video ID")
    for index, result in enumerate(results, 1):
        table.add_row(
            str(index),
            escape(result.title),
            escape(", ".join(result.artists)),
            escape(result.album),
            result.duration or "--:--",
            result.type_label,
            result.video_id,
        )
    _console.print(table)
    return 0


def _cmd_playlists(args: argparse.Namespace) -> int:
    # `downloaded` is a local (non-synced) list and needs no sign-in/library.
    if args.playlists_command == "downloaded":
        return _playlists_downloaded(args)
    client = build_client(args)
    library = client.library
    if not library.authenticated:
        _errors.print(
            "music-cli: not signed in — sign in first with 'music-cli login'",
            style="bold red",
        )
        return 1
    action = args.playlists_command
    if action == "list":
        return _playlists_list(args, library)
    if action == "tracks":
        return _playlists_tracks(args, library)
    if action == "play":
        return _playlists_play(args, library)
    if action == "create":
        playlist_id = library.create_playlist(args.name)
        _console.print(f"Created playlist “{escape(args.name)}” ({playlist_id})")
    elif action == "rename":
        playlist_id = _playlist_id(args.id, library)
        library.rename_playlist(playlist_id, args.name)
        _console.print(f"Renamed playlist to “{escape(args.name)}”")
    elif action == "add":
        playlist_id = _playlist_id(args.id, library)
        library.add_tracks(playlist_id, args.video_ids)
        _console.print(
            f"Added {len(args.video_ids)} track(s) to playlist {playlist_id}"
        )
    elif action == "remove":
        playlist_id = _playlist_id(args.id, library)
        library.remove_track(playlist_id, args.video_id)
        # If the daemon is playing this playlist, drop the track from its
        # queue and loop snapshot too.
        ipc.sync_playlist_removal(playlist_id, args.video_id)
        _console.print(f"Removed {args.video_id} from playlist {playlist_id}")
    return 0


def _playlist_id(value: str, library: Any) -> str:
    """Resolve a playlist id or a row number from ``playlists list``.

    The list prints 1-based row numbers, so users can pass one of those
    instead of the long id. Real playlist ids are never all digits.
    """
    if not value.isdigit():
        return value
    playlists = library.playlists()
    index = int(value)
    if not 1 <= index <= len(playlists):
        raise PlayerError(
            f"no playlist #{index} — 'music-cli playlists list' "
            f"shows {len(playlists)} playlist(s)"
        )
    return playlists[index - 1].playlist_id


def _playlists_list(args: argparse.Namespace, library: Any) -> int:
    playlists = library.playlists()
    if args.json:
        for playlist in playlists:
            _print_json(
                {
                    "playlist_id": playlist.playlist_id,
                    "title": playlist.title,
                    "track_count": playlist.track_count,
                }
            )
        return 0
    table = Table()
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", style="bold")
    table.add_column("Tracks", justify="right")
    table.add_column("ID")
    for index, playlist in enumerate(playlists, 1):
        table.add_row(
            str(index),
            escape(playlist.title),
            playlist.track_count,
            playlist.playlist_id,
        )
    _console.print(table)
    return 0


def _playlists_tracks(args: argparse.Namespace, library: Any) -> int:
    tracks = library.tracks(_playlist_id(args.id, library))
    if args.json:
        for track in tracks:
            _print_json(
                {
                    "video_id": track.video_id,
                    "title": track.title,
                    "artists": track.artists,
                    "duration": track.duration,
                }
            )
        return 0
    table = Table()
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", style="bold")
    table.add_column("Artists")
    table.add_column("Time")
    table.add_column("Video ID")
    for index, track in enumerate(tracks, 1):
        table.add_row(
            str(index),
            escape(track.title),
            escape(", ".join(track.artists)),
            format_duration(track.duration) or "--:--",
            track.video_id,
        )
    _console.print(table)
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    """Download a track for offline listening, streaming progress.

    When ``video_id`` is omitted the currently playing track is used.
    Runs through the daemon (which owns the audio cache) so the progress UI
    and the Downloads list stay in sync with the TUI.
    """
    _ensure_daemon(args)
    video_id = args.video_id
    if video_id is None:
        status_data = _send(args, {"cmd": "status"})
        if status_data is None:
            return 1
        track = status_data.get("track")
        if track is None:
            _errors.print(
                "music-cli: nothing is playing — specify a track id to download",
                style="bold red",
            )
            return 1
        video_id = track["video_id"]
    try:
        with _console.status("Downloading…", spinner="dots") as status:
            response = ipc.send_play_request(
                {"cmd": "download", "video_id": video_id},
                on_progress=lambda pct: status.update(
                    "Downloading…" if pct is None else f"Downloading… {pct:.0f}%"
                ),
            )
    except PlayerError as error:
        _errors.print(f"music-cli: {error}", style="bold red")
        return 1
    if not response.get("ok"):
        _errors.print(
            f"music-cli: {response.get('error', 'unknown error')}", style="bold red"
        )
        return 1
    _console.print(
        f"Downloaded {video_id} for offline listening — "
        "find it under 'music-cli playlists downloaded'",
        style="green",
    )
    return 0


def _playlists_downloaded(args: argparse.Namespace) -> int:
    """List locally downloaded tracks (the non-synced Downloads list)."""
    from .storage.state import DownloadsStore

    store = DownloadsStore()
    try:
        tracks = store.recent()
    finally:
        store.close()
    if args.json:
        for track in tracks:
            _print_json(
                {
                    "video_id": track.video_id,
                    "title": track.title,
                    "artists": list(track.artists),
                    "duration": track.duration,
                }
            )
        return 0
    if not tracks:
        _console.print("No downloads yet — use 'music-cli download <id>'")
        return 0
    table = Table()
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", style="bold")
    table.add_column("Artists")
    table.add_column("Time")
    table.add_column("Video ID")
    for index, track in enumerate(tracks, 1):
        table.add_row(
            str(index),
            escape(track.title),
            escape(", ".join(track.artists)),
            format_duration(track.duration) or "--:--",
            track.video_id,
        )
    _console.print(table)
    return 0


def _playlists_play(args: argparse.Namespace, library: Any) -> int:
    """Play a playlist from ``--track`` (1-based) via the daemon.

    Only the start index matters here; the daemon queues the rest of the
    playlist for auto-next, so playback continues in order.
    """
    playlist_id = _playlist_id(args.id, library)
    _ensure_daemon(args)
    request: dict[str, Any] = {
        "cmd": "play",
        "playlist_id": playlist_id,
        "playlist_index": max(args.track - 1, 0),
    }
    with _console.status("Resolving stream…", spinner="dots"):
        data = _send(args, request, timeout=180.0)
    if data is None:
        return 1
    _console.print(_track_line(data))
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    store = PlayHistoryStore()
    try:
        tracks = store.recent(args.limit)
    finally:
        store.close()
    if args.json:
        for track in tracks:
            _print_json(
                {
                    "video_id": track.video_id,
                    "title": track.title,
                    "artists": list(track.artists),
                    "duration": track.duration,
                    "played": track.played,
                }
            )
        return 0
    if not tracks:
        _console.print("No history")
        return 0
    table = Table()
    table.add_column("#", justify="right", style="dim")
    table.add_column("Title", style="bold")
    table.add_column("Artists")
    table.add_column("Time")
    table.add_column("Plays", justify="right")
    for index, track in enumerate(tracks, 1):
        table.add_row(
            str(index),
            escape(track.title),
            escape(", ".join(track.artists)),
            format_duration(track.duration) or "--:--",
            str(track.played),
        )
    _console.print(table)
    return 0


def _duration_seconds(raw: Any) -> float | None:
    """Normalize a duration to seconds: numbers pass through, "m:ss"/"h:mm:ss" strings parse."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw >= 0 else None
    if not isinstance(raw, str):
        return None
    try:
        parts = [int(part) for part in raw.split(":")]
    except ValueError:
        return None
    if len(parts) == 2:
        minutes, seconds = parts
        if seconds < 0 or seconds >= 60 or minutes < 0:
            return None
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        if seconds < 0 or seconds >= 60 or minutes < 0 or minutes >= 60 or hours < 0:
            return None
        return hours * 3600 + minutes * 60 + seconds
    return None


def _active_line_index(synced: list[tuple[float, str]], position: float) -> int:
    """Index of the synced line currently sounding at ``position``."""
    index = -1
    for i, (start, _line) in enumerate(synced):
        if start <= position:
            index = i
        else:
            break
    return index


def _cmd_lyrics(args: argparse.Namespace) -> int:
    title, artists, duration, position = None, None, None, None
    query = " ".join(args.query).strip()
    if query:
        client = build_client(args)
        results = client.search(query, limit=1, filter="songs")
        if not results:
            _console.print(
                f"No results for “{escape(query)}”",
                style="dim",
            )
            return 0
        result = results[0]
        title = result.title
        artists = list(result.artists)
        duration = _duration_seconds(result.duration)
    else:
        _ensure_daemon(args)
        data = _send(args, {"cmd": "status"})
        if data is None:
            return 1
        track = data.get("track")
        if not track:
            _errors.print(
                "music-cli: nothing is playing — pass a query to fetch lyrics "
                "for another track",
                style="bold red",
            )
            return 1
        title = track.get("title") or "Unknown"
        artists = list(track.get("artists") or [])
        duration = _duration_seconds(track.get("duration")) or _duration_seconds(
            data.get("duration")
        )
        position = _duration_seconds(data.get("position"))

    fetched = fetch_lyrics(title, tuple(artists), duration)
    active = (
        _active_line_index(fetched.synced, position) if position is not None else None
    )
    if args.json:
        _print_json(
            {
                "title": title,
                "artists": artists,
                "duration": duration,
                "position": position,
                "active_line": active,
                "synced": [[t, line] for t, line in fetched.synced],
                "plain": fetched.plain,
            }
        )
        return 0

    line = Text()
    line.append(title, style="bold")
    if artists:
        line.append(f" — {', '.join(artists)}", style="dim")
    _console.print(line)
    if fetched.synced:
        for i, (start, text) in enumerate(fetched.synced):
            row = Text()
            row.append(f"[{format_duration(start) or '--:--'}] ", style="dim")
            row.append(text, style="bold green" if i == active else "")
            _console.print(row)
    elif fetched.plain:
        _console.print(fetched.plain)
    else:
        _console.print(f"No lyrics found for “{escape(title)}”", style="dim")
    return 0


def _cmd_rpc(args: argparse.Namespace) -> int:
    """Configure or toggle Discord Rich Presence.

    Settings live in the shared database so they apply to the daemon whether
    it is already running or starts later. A running daemon is asked to
    reload them immediately; when none is running the saved settings simply
    take effect on the next playback session.
    """
    store = SettingsStore()
    try:
        if args.rpc_command == "setup":
            return _rpc_setup(args, store)
        return _rpc_toggle(store)
    finally:
        store.close()


def _rpc_setup(args: argparse.Namespace, store: SettingsStore) -> int:
    application_id = args.application_id.strip()
    if not (application_id.isdigit() and 17 <= len(application_id) <= 20):
        _errors.print(
            "music-cli: the application id must be the numeric Client ID "
            "from discord.com/developers/applications",
            style="bold red",
        )
        return 2
    store.set(SETTING_DISCORD_RPC_APP_ID, application_id)
    if not store.get_bool(SETTING_DISCORD_RPC):
        _console.print(
            "Discord RPC application id saved — enable it with 'music-cli rpc toggle'"
        )
        return 0
    data = _reload_rpc()
    if data is None:
        _console.print(
            "Discord RPC application id saved — it will apply when the player restarts"
        )
        return 0
    return _print_rpc_state(data, prefix="Discord RPC application id saved — ")


def _rpc_toggle(store: SettingsStore) -> int:
    application_id = (store.get(SETTING_DISCORD_RPC_APP_ID) or "").strip()
    if not application_id:
        _errors.print(
            "music-cli: set a Discord application id first with "
            "'music-cli rpc setup <application-id>'",
            style="bold red",
        )
        return 1
    enabled = not store.get_bool(SETTING_DISCORD_RPC)
    store.set(SETTING_DISCORD_RPC, enabled)
    data = _reload_rpc()
    if data is not None:
        return _print_rpc_state(data)
    if enabled:
        _console.print("Discord RPC on — it will connect when the player starts")
    else:
        _console.print("Discord RPC off")
    return 0


def _reload_rpc() -> dict[str, Any] | None:
    """Ask a running daemon to apply the saved RPC settings.

    Returns its state dict, or ``None`` when no daemon is running (the
    settings are still persisted and apply on the next daemon start).
    """
    try:
        # The daemon answers this inline, and a Discord handshake can take a
        # few seconds, so allow more than the usual request timeout.
        response = ipc.send_request({"cmd": "rpc_reload"}, timeout=10.0)
    except PlayerError:
        return None
    if not response.get("ok"):
        _errors.print(
            f"music-cli: {response.get('error', 'unknown error')}", style="bold red"
        )
        return None
    data = response.get("data")
    return data if isinstance(data, dict) else None


def _print_rpc_state(data: dict[str, Any], *, prefix: str = "") -> int:
    if not data.get("enabled"):
        _console.print(f"{prefix}Discord RPC off")
    elif data.get("connected"):
        _console.print(f"{prefix}Discord RPC on — connected to Discord")
    elif data.get("error"):
        _console.print(
            f"{prefix}Discord RPC on, but not connected: {escape(str(data['error']))}",
            style="yellow",
        )
    else:
        _console.print(f"{prefix}Discord RPC on — waiting for Discord")
    return 0


AUTO_NEXT_V2_INSTALL_HINT = "install the optional ML dependencies first: uv tool install 'music-cli[auto-next-v2]'"


def _confirm(prompt: str) -> bool:
    """Ask a y/N question (default no); EOF counts as no."""
    try:
        answer = input(prompt)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _reload_auto_next_v2() -> dict[str, Any] | None:
    """Ask a running daemon to (un)load its auto-next-v2 engine from settings.

    Returns its ``{enabled, model_ready, indexed}`` dict, or ``None`` when
    no daemon is running (the saved setting still applies on next start).
    """
    try:
        response = ipc.send_request({"cmd": "auto_next_v2_reload"}, timeout=10.0)
    except PlayerError:
        return None
    if not response.get("ok"):
        _errors.print(
            f"music-cli: {response.get('error', 'unknown error')}", style="bold red"
        )
        return None
    data = response.get("data")
    return data if isinstance(data, dict) else None


def _cmd_auto_next_v2(args: argparse.Namespace) -> int:
    if args.auto_next_v2_command == "enable":
        return _auto_next_v2_enable(args)
    if args.auto_next_v2_command == "disable":
        return _auto_next_v2_disable(args)
    return _auto_next_v2_status(args)


def _auto_next_v2_enable(args: argparse.Namespace) -> int:
    """Warn + confirm, download the model, flip the setting, backfill.

    Order matters (spec decision 1): the optional deps are checked and the
    compute warning confirmed *before* anything is downloaded or flipped,
    and the setting only flips after a successful download.
    """
    from .auto_next_v2 import model as auto_next_v2_model

    missing = auto_next_v2_model.missing_auto_next_v2_dependencies()
    if missing:
        _errors.print(
            f"music-cli: auto-next-v2 needs missing dependencies "
            f"({', '.join(missing)}) — {escape(AUTO_NEXT_V2_INSTALL_HINT)}",
            style="bold red",
        )
        return 1
    if not args.yes:
        _console.print(
            "Auto-next v2 downloads an embedding model (~600 MB) plus several "
            "GB of optional ML dependencies (the auto-next-v2 extra). While it "
            "is enabled, embedding runs neural-network inference in the "
            "background — CPU (or GPU if available) time, RAM held by the "
            "loaded model, heat and battery drain — for the initial "
            "backfill and for every newly played track.",
            style="yellow",
        )
        if not _confirm("Enable auto-next-v2? [y/N] "):
            _console.print("Aborted — nothing downloaded, auto-next-v2 still off")
            return 1
    try:
        auto_next_v2_model.ensure_model_downloaded()
    except Exception as error:  # noqa: BLE001 — report any download failure
        _errors.print(f"music-cli: model download failed: {error}", style="bold red")
        return 1
    store = SettingsStore()
    try:
        store.set(SETTING_AUTO_NEXT_V2, True)
    finally:
        store.close()
    data = _reload_auto_next_v2()
    if data is None:
        _console.print("Auto-next v2 on — it will apply when the player next starts")
    else:
        _console.print("Auto-next v2 on")
    _auto_next_v2_backfill()
    return 0


def _auto_next_v2_backfill() -> int:
    """Embed every cached track that has no embedding yet, with progress.

    Re-checks the enabled setting between tracks so ``auto-next-v2 disable``
    stops the pass. Returns how many tracks were newly embedded.
    """
    from .auto_next_v2.engine import backfill_embeddings
    from .auto_next_v2.model import ClapEmbedder
    from .auto_next_v2.store import AutoNextV2Store
    from .storage.cache import AudioCache

    cache = AudioCache()
    store = AutoNextV2Store()
    settings = SettingsStore()
    try:

        def on_progress(done: int, total: int, video_id: str) -> None:
            _console.print(f"Embedding {done}/{total} ({video_id})…", style="dim")

        embedded = backfill_embeddings(
            cache.iter_cached(),
            store,
            ClapEmbedder(),
            is_enabled=lambda: settings.get_bool(SETTING_AUTO_NEXT_V2, False),
            on_progress=on_progress,
        )
    finally:
        cache.close()
        store.close()
        settings.close()
    _console.print(f"Auto-next v2 indexed {embedded} cached track(s)")
    return embedded


def _auto_next_v2_disable(args: argparse.Namespace) -> int:
    """Turn auto-next-v2 off immediately; ``--purge`` also deletes its data."""
    if args.purge and not args.yes:
        _console.print(
            "This deletes the downloaded auto-next-v2 model (~600 MB), all "
            "track embeddings and all like/dislike feedback."
        )
        if not _confirm("Delete auto-next-v2 model and data? [y/N] "):
            _console.print("Aborted — auto-next-v2 unchanged")
            return 1
    store = SettingsStore()
    try:
        store.set(SETTING_AUTO_NEXT_V2, False)
    finally:
        store.close()
    _reload_auto_next_v2()
    if args.purge:
        from .auto_next_v2.model import model_dir
        from .auto_next_v2.store import AutoNextV2Store

        shutil.rmtree(model_dir(), ignore_errors=True)
        auto_next_v2_store = AutoNextV2Store()
        try:
            auto_next_v2_store.purge()
        finally:
            auto_next_v2_store.close()
        _console.print("Auto-next v2 off — model, embeddings and feedback deleted")
    else:
        _console.print(
            "Auto-next v2 off — model and data kept "
            "(re-enable with 'music-cli auto-next-v2 enable')"
        )
    return 0


def _auto_next_v2_status(args: argparse.Namespace) -> int:
    from .auto_next_v2.model import model_is_downloaded
    from .auto_next_v2.store import AutoNextV2Store

    settings = SettingsStore()
    try:
        enabled = settings.get_bool(SETTING_AUTO_NEXT_V2, False)
    finally:
        settings.close()
    store = AutoNextV2Store()
    try:
        indexed = store.embedding_count()
        counts = store.rating_counts()
    finally:
        store.close()
    downloaded = model_is_downloaded()
    data = {
        "enabled": enabled,
        "auto_next_v2": enabled,
        "model_ready": downloaded,
        "model_downloaded": downloaded,
        "indexed": indexed,
        "indexed_tracks": indexed,
        "likes": counts.get("like", 0),
        "dislikes": counts.get("dislike", 0),
    }
    if args.json:
        _print_json(data)
        return 0
    _console.print(f"Auto-next v2 {'on' if enabled else 'off'}")
    _console.print(
        f"Model {'downloaded' if downloaded else 'not downloaded'} "
        f"({data['indexed_tracks']} indexed track(s))"
    )
    _console.print(f"Likes {data['likes']} · Dislikes {data['dislikes']}")
    return 0


def _cmd_feedback(args: argparse.Namespace) -> int:
    """like/dislike: rate the current track (or --video-id) via the daemon."""
    kind = "like" if args.command == "like" else "dislike"
    _ensure_daemon(args)
    request: dict[str, Any] = {"cmd": "feedback", "kind": kind}
    if args.video_id:
        request["video_id"] = args.video_id
    data = _send(args, request)
    if data is None:
        return 1
    rating = data.get("rating")
    label = (
        "Liked"
        if rating == "like"
        else "Disliked"
        if rating == "dislike"
        else "Rating cleared"
    )
    _console.print(f"{label} {data.get('video_id') or ''}".strip())
    if not data.get("auto_next_v2_enabled"):
        _console.print(
            "Auto-next v2 is off — enable it with 'music-cli auto-next-v2 enable'",
            style="dim",
        )
    return 0


_DISPATCH = {
    "play": _cmd_play,
    "download": _cmd_download,
    "pause": _cmd_transport,
    "resume": _cmd_resume,
    "toggle": _cmd_transport,
    "next": _cmd_next,
    "stop": _cmd_stop,
    "seek": _cmd_seek,
    "volume": _cmd_volume,
    "mute": _cmd_state,
    "loop": _cmd_state,
    "auto-next": _cmd_state,
    "status": _cmd_status,
    "queue": _cmd_queue,
    "search": _cmd_search,
    "playlists": _cmd_playlists,
    "history": _cmd_history,
    "lyrics": _cmd_lyrics,
    "rpc": _cmd_rpc,
    "auto-next-v2": _cmd_auto_next_v2,
    "like": _cmd_feedback,
    "dislike": _cmd_feedback,
}
