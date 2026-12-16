"""Playback daemon: owns the session behind the IPC Unix socket.

The daemon is the only process that plays audio in CLI mode. The CLI spawns
it detached (``python -m music_cli.daemon``) and talks to it over the
protocol in :mod:`music_cli.ipc`.

The player's :meth:`pump` method processes bus messages (or
services the platform event loop on macOS), so the serve loop is
single-threaded: it polls the socket with a ~20ms timeout and
calls ``pump`` between connections."""

from __future__ import annotations

import argparse
import json
import logging
import select
import signal
import socket
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from . import ipc
from .core.errors import PlayerError

if TYPE_CHECKING:
    from .player.base import MediaCommand
    from .session import PlaybackSession

logger = logging.getLogger(__name__)

_STATE_VALUES = ("on", "off", "toggle")
_PLAY_TARGETS = ("query", "video_id", "playlist_id", "album_id", "queue_index")
#: Seconds a stopped, un-subscribed daemon lingers before exiting itself.
IDLE_TIMEOUT = 30.0
#: Cap per-subscriber bytes buffered awaiting a writable socket.
_MAX_SUBSCRIBER_BYTES = 1 << 20
#: Heartbeat interval at which the current status is re-pushed.
_HEARTBEAT = 0.5

# Guards the subscriber deques and their sends. Worker threads (download
# progress hooks) flush the same buffers the serve loop drains; without the
# lock two threads can both pass the ``while buffer`` check and one pops an
# empty deque (IndexError), or their sends interleave and corrupt the stream.
# Held for whole flush/push operations, never around blocking calls: the
# sends inside are non-blocking.
_subscriber_lock = threading.Lock()


def _push_download_progress(
    subscribers: dict[socket.socket, deque[bytes]], status: dict
) -> None:
    """Enqueue and immediately flush a download-progress event.

    Runs inside a play request, while the serve loop is blocked in the
    download, so buffering alone would never flush until the download ends.
    Each hook call pushes straight onto the wire instead.
    """
    payload = json.dumps(status).encode() + b"\n"
    with _subscriber_lock:
        for _conn, buffer in list(subscribers.items()):
            buffer.append(payload)
        for conn in list(subscribers.keys()):
            _flush_subscriber(conn, subscribers)


def handle_request(session: PlaybackSession, request: dict, rpc: Any = None) -> dict:
    """Pure dispatch: one request dict -> one response dict. No socket I/O.

    Every failure is reported in the response, never raised: the daemon must
    survive bad requests and buggy commands alike. ``rpc`` is the daemon's
    Discord presence manager; it is optional so dispatch stays testable
    without one.
    """
    try:
        return _dispatch(session, request, rpc)
    except PlayerError as error:
        return {"ok": False, "error": str(error)}
    except Exception as error:  # noqa: BLE001 — daemon boundary: a bug in one
        # command must not take down playback for every later request.
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def _dispatch(session: PlaybackSession, request: dict, rpc: Any = None) -> dict:
    cmd = request.get("cmd")
    if cmd == "play":
        return _play(session, request)
    if cmd == "pause":
        session.pause()
    elif cmd == "resume":
        resumed = _resume(session)
        if resumed is not None:
            return resumed
    elif cmd == "toggle":
        session.toggle()
    elif cmd == "next":
        session.next_track()  # None just means the queue ran out
    elif cmd == "seek":
        return _seek(session, request)
    elif cmd == "volume":
        return _volume(session, request)
    elif cmd in ("mute", "loop", "auto_next"):
        return _toggle_state(session, cmd, request)
    elif cmd == "queue":
        return {"ok": True, "data": session.queue()}
    elif cmd == "queue_add":
        return {
            "ok": True,
            "data": session.queue_add(
                video_id=request.get("video_id", ""),
                title=request.get("title", ""),
                query=request.get("query", ""),
            ),
        }
    elif cmd == "queue_clear":
        return {"ok": True, "data": {"cleared": session.clear_queue()}}
    elif cmd == "stop":
        session.stop()
        return {"ok": True, "data": session.status()}
    elif cmd == "remove_download":
        session.remove_download(request["video_id"])
        return {"ok": True, "data": None}
    elif cmd == "playlist_track_removed":
        return {
            "ok": True,
            "data": session.playlist_track_removed(
                request["playlist_id"], request["video_id"]
            ),
        }
    elif cmd == "rpc_reload":
        if rpc is None:
            return {"ok": False, "error": "Discord RPC is not available"}
        return {"ok": True, "data": rpc.reload()}
    elif cmd == "feedback":
        return _feedback(session, request)
    elif cmd == "auto_next_v2_reload":
        return {"ok": True, "data": session.reload_auto_next_v2()}
    elif cmd == "quit":
        return {"ok": True, "data": None}
    elif cmd != "status":
        return {"ok": False, "error": f"unknown command: {cmd!r}"}
    # "status" falls through, as do the transport commands above.
    return {"ok": True, "data": session.status()}


def _play(session: PlaybackSession, request: dict) -> dict:
    targets = [key for key in _PLAY_TARGETS if key in request]
    if len(targets) != 1:
        return {
            "ok": False,
            "error": (
                "play requires exactly one of: query, video_id, playlist_id,"
                " album_id, queue_index"
            ),
        }
    # Launch flags first: they must shape playback before the track starts.
    if "volume" in request:
        session.set_volume(volume=request["volume"])
    if "loop" in request:
        session.set_loop("on" if request["loop"] else "off")
    if "auto_next" in request:
        session.set_auto_next("on" if request["auto_next"] else "off")
    target = targets[0]
    if target == "query":
        session.play_query(request["query"])
    elif target == "video_id":
        if request.get("from_downloads"):
            session.play_download(request["video_id"], request.get("title", ""))
        else:
            session.play_video(request["video_id"], request.get("title", ""))
    elif target == "playlist_id":
        session.play_playlist(request["playlist_id"], request.get("playlist_index", 0))
    elif target == "album_id":
        session.play_album(request["album_id"], request.get("album_index", 0))
    else:
        session.play_queue_track(request["queue_index"])
    return {"ok": True, "data": session.status()}


def _resume(session: PlaybackSession) -> dict | None:
    """Resume playback, falling back to the last history track when idle.

    Returns an error response when there is nothing to resume, else None.
    """
    if session.client.current is None:
        if session.resume_last() is None:
            return {
                "ok": False,
                "error": "nothing to resume — play history is empty",
            }
    else:
        session.resume()
    return None


def _dispatch_media_command(session: PlaybackSession, command: MediaCommand) -> None:
    """Run one command from the system Now Playing controls.

    Called on the serve loop, where AVFoundation playback is safe to touch.
    Failures are contained here: a media key must never take down the daemon.
    """
    try:
        if command.name == "play":
            _resume(session)
        elif command.name == "pause":
            session.pause()
        elif command.name == "toggle":
            session.toggle()
        elif command.name == "next":
            session.next_track()  # None just means the queue ran out
        elif command.name == "previous":
            # No previous-track engine yet: restart the current track, which
            # is the usual meaning of "previous" on a single-track history.
            session.seek(position=0.0)
        elif command.name == "stop":
            session.stop()
        elif command.name == "seek" and command.position is not None:
            session.seek(position=command.position)
    except PlayerError as error:
        logger.warning("media command %s failed: %s", command.name, error)
    except Exception:
        logger.exception("media command %s crashed", command.name)


def _apply_media_commands(
    session: PlaybackSession,
    media: Any,
    pending_plays: dict,
    eof: threading.Event,
    play_generation: int,
) -> tuple[int, bool]:
    """Drain queued system media commands and run them on the serve loop.

    A media command that clearly replaces playback (``next``, ``stop``)
    supersedes pending background fetches exactly like the equivalent socket
    request, so the user's latest intent always wins. Returns the updated play
    generation and whether any command was handled.
    """
    commands = media.drain()
    for command in commands:
        if command.name in _MEDIA_SUPERSEDING_COMMANDS:
            play_generation += 1
            _supersede_pending_plays(pending_plays)
            eof.clear()
        _dispatch_media_command(session, command)
    return play_generation, bool(commands)


def _feedback(session: PlaybackSession, request: dict) -> dict:
    """Record a like/dislike/clear or a rec_good/rec_bad mark; defaults to the
    playing track server-side.

    Deliberately not a superseding command: rating must never cancel an
    in-flight play/next.
    """
    kind = request.get("kind")
    if kind not in ("like", "dislike", "clear", "rec_good", "rec_bad"):
        return {"ok": False, "error": f"unknown feedback kind: {kind!r}"}
    return {
        "ok": True,
        "data": session.set_feedback(request.get("video_id", ""), kind),
    }


def _seek(session: PlaybackSession, request: dict) -> dict:
    if "offset" in request:
        session.seek(offset=request["offset"])
    elif "position" in request:
        session.seek(position=request["position"])
    else:
        return {"ok": False, "error": "seek requires offset or position"}
    return {"ok": True, "data": session.status()}


def _volume(session: PlaybackSession, request: dict) -> dict:
    if "level" in request:
        session.set_volume(volume=request["level"])
    elif "delta" in request:
        session.set_volume(delta=request["delta"])
    else:
        return {"ok": False, "error": "volume requires level or delta"}
    return {"ok": True, "data": {"volume": session.client.player.volume}}


def _toggle_state(session: PlaybackSession, cmd: str, request: dict) -> dict:
    state = request.get("state")
    if state not in _STATE_VALUES:
        return {"ok": False, "error": f"{cmd} requires state on|off|toggle"}
    setters = {"mute": session.set_muted, "loop": session.set_loop}
    setter = setters.get(cmd, session.set_auto_next)
    return {"ok": True, "data": {cmd: setter(state)}}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="music-cli-daemon",
        description="music-cli playback daemon (spawned by the CLI).",
    )
    parser.add_argument(
        "--cookies", metavar="FILE", default=None, help="Netscape cookie file"
    )
    parser.add_argument("--volume", type=int, default=80, help="initial volume")
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=IDLE_TIMEOUT,
        help="seconds idle before the daemon exits itself",
    )
    return parser.parse_args(argv)


def _claim_socket(path) -> socket.socket:
    """Bind the control socket, refusing to start over a live daemon.

    A stale socket file (previous daemon killed without cleanup) refuses
    connections and is simply unlinked.
    """
    if path.exists():
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()
        else:
            print("music-cli: daemon already running", file=sys.stderr)
            sys.exit(1)
        finally:
            probe.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(5)
    return server


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    from .client import MusicClient
    from .player import create_media_control
    from .rpc import DiscordPresence
    from .session import PlaybackSession  # lazy: absent at module-import time
    from .storage.cache import AudioCache
    from .yt.cookies import Cookies

    cookies = Cookies.from_file(args.cookies) if args.cookies else None
    client = MusicClient(cookies=cookies, volume=args.volume, cache=AudioCache())
    session = PlaybackSession(client)
    # Discord presence is daemon-owned: it must survive the CLI command that
    # started playback and follow every track change without a frontend.
    presence = DiscordPresence(session.settings)
    media = create_media_control()
    if media is not None:
        try:
            media.start()
        except Exception:
            logger.exception("could not start macOS media controls")
            media.close()
            media = None

    path = ipc.socket_path()
    server = _claim_socket(path)
    events_path = ipc.events_socket_path()
    event_server = _claim_socket(events_path)
    # Track-end fires from a player notification; the flag lets the
    # serve loop run auto-next on the main thread, where pump() runs.
    eof = threading.Event()
    session.client.on_track_end = eof.set
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: stop.set())
    try:
        _serve(
            session,
            server,
            event_server,
            eof,
            stop,
            args.idle_timeout,
            media=media,
            presence=presence,
        )
    finally:
        server.close()
        event_server.close()
        path.unlink(missing_ok=True)
        events_path.unlink(missing_ok=True)
        if media is not None:
            media.close()
        presence.close()
        session.close()


def _download_hook(
    subscribers: dict[socket.socket, deque[bytes]],
) -> Callable[[dict[str, Any]], None]:
    """A yt-dlp progress hook that pushes the download percent to subscribers.

    ``percent`` is None when the total size is unknown (yt-dlp only gives an
    estimate / no total), so the TUI can fall back to an indeterminate hint.
    """

    def hook(progress: dict[str, Any]) -> None:
        if progress.get("status") == "finished":
            _push_download_progress(
                subscribers, {"event": "download", "finished": True}
            )
            return
        if progress.get("status") != "downloading":
            return
        total = progress.get("total_bytes") or progress.get("total_bytes_estimate")
        downloaded = progress.get("downloaded_bytes") or 0
        percent = round(downloaded / total * 100) if total else None
        _push_download_progress(
            subscribers,
            {"event": "download", "percent": percent, "downloaded": downloaded},
        )

    return hook


class _PlaySuperseded(Exception):
    """Abort a fetch whose track a newer play request has replaced.

    Raised from the yt-dlp progress hook so a superseded download stops
    writing bytes instead of finishing just to be thrown away.
    """


class _AsyncPlay:
    """A single-track ``play`` running in the background.

    A worker thread does the network work (search, resolve, download into the
    cache) so the serve loop keeps answering other requests; the ready file is
    handed to the main thread, where player playback actually starts.
    Download progress is streamed to the client so its socket stays alive.

    Each request carries the play generation it was started under. A newer
    play request supersedes (cancels) every older one: the user's latest
    selection must win, even when the stale fetch finishes later.
    """

    def __init__(
        self, conn: socket.socket, request: dict[str, Any], generation: int = 0
    ) -> None:
        self.conn = conn
        self.request = request
        self.generation = generation
        self.cancelled = threading.Event()
        # Serialises worker progress lines with the serve loop's superseded
        # response on the same connection; interleaved writes would corrupt
        # the newline-delimited JSON stream.
        self.send_lock = threading.Lock()
        self.client: Any = None
        self.ready = threading.Event()
        self.stream: Any = None
        self.error: Exception | None = None

    def progress(self, info: dict[str, Any]) -> None:
        """yt-dlp progress hook: feed subscribers and stream to the client.

        The subscriber feed drives the TUI's live "Downloading… N%" status
        during an async play; the client connection carries the plain
        ``type: progress`` lines for headless callers. A cancelled slot
        aborts the download immediately.
        """
        if self.cancelled.is_set():
            raise _PlaySuperseded
        if self.client is not None:
            events = self.client.download_progress
            if events is not None:
                events(info)
        if info.get("status") != "downloading":
            return
        total = info.get("total_bytes") or info.get("total_bytes_estimate")
        downloaded = info.get("downloaded_bytes") or 0
        percent = round(downloaded / total * 100) if total else None
        try:
            payload = json.dumps({"type": "progress", "percent": percent}).encode()
            with self.send_lock:
                self.conn.sendall(payload + b"\n")
        except OSError:
            pass  # client gave up; keep downloading so the track is still cached


_ASYNC_PLAY_TARGETS = ("video_id", "query")
#: Commands that express a new playback intent and therefore supersede any
#: background play that is still fetching/downloading.
_SUPERSEDING_COMMANDS = ("next", "stop", "resume")
#: System media commands that clearly replace playback and therefore supersede
#: a pending background fetch. ``play`` is absent on purpose: a fetch has already
#: stopped the old player, so resuming it would be a no-op -- cancelling the
#: user's selection here would leave the daemon silent on a stale paused track.
#: ``previous`` only restarts the current track, so it does not cancel a fetch.
_MEDIA_SUPERSEDING_COMMANDS = ("next", "stop")


def _is_async_play(request: dict[str, Any]) -> bool:
    """Whether ``request`` can run on the async single-track play path."""
    has_playlist = any(k in request for k in ("playlist_id", "album_id", "queue_index"))
    return ("video_id" in request or "query" in request) and not has_playlist


def _starts_or_replaces_playback(cmd: Any, request: dict[str, Any]) -> bool:
    """Whether this request begins/changes playback and must preempt fetches.

    A malformed ``play`` (no target, or several) is left alone: it is a bad
    request, not a selection, and must not cancel what the user is fetching.
    """
    if cmd in _SUPERSEDING_COMMANDS:
        return True
    return cmd == "play" and sum(key in request for key in _PLAY_TARGETS) == 1


def _spawn_async_play(
    session: PlaybackSession,
    request: dict[str, Any],
    conn: socket.socket,
    *,
    generation: int = 0,
) -> _AsyncPlay:
    """Apply launch flags and start the background resolve+download for a play."""
    slot = _AsyncPlay(conn, request, generation)
    slot.client = session.client
    # The requested track replaces whatever is playing now: stop it up front
    # (exactly like the synchronous play path) so the old audio doesn't keep
    # playing while the new track resolves and downloads. The serve loop
    # pumps after, so no explicit pump is needed.
    session.client.player.stop()
    # Launch flags must shape playback before the track starts.
    if "volume" in request:
        session.set_volume(volume=request["volume"])
    if "loop" in request:
        session.set_loop("on" if request["loop"] else "off")
    if "auto_next" in request:
        session.set_auto_next("on" if request["auto_next"] else "off")
    target = "video_id" if "video_id" in request else "query"
    threading.Thread(
        target=_async_play_worker,
        args=(session, target, request, slot),
        daemon=True,
        name="play-prep",
    ).start()
    return slot


def _async_play_worker(
    session: PlaybackSession,
    target: str,
    request: dict[str, Any],
    slot: _AsyncPlay,
) -> None:
    """Thread body: network-only resolve+download; the serve loop starts playback."""
    try:
        stream = session.prepare_play(target, request, progress=slot.progress)
        # A newer play may have superseded this one while it was resolving;
        # never hand a stale stream to the main thread.
        if not slot.cancelled.is_set():
            slot.stream = stream
    except _PlaySuperseded:
        pass  # user picked another track; drop this fetch silently
    except Exception as error:  # noqa: BLE001 — daemon boundary; report to client
        slot.error = error
    finally:
        slot.ready.set()


def _is_cached_play(session: PlaybackSession, request: dict[str, Any]) -> bool:
    """Whether a single-track play can start from the local cache right now.

    Cached tracks (including offline downloads) need no network at all, so
    they are started synchronously on the serve loop instead of being queued
    behind a possibly slow or hanging background fetch.
    """
    video_id = request.get("video_id")
    if not video_id:
        return False
    cache = getattr(session.client, "cache", None)
    return cache is not None and cache.path_for(video_id) is not None


def _should_async_play(session: PlaybackSession, request: dict[str, Any]) -> bool:
    """Whether this play needs the background resolve+download worker.

    Cached tracks (including offline downloads) start synchronously instead:
    the user's selection must never wait behind a network fetch.
    """
    return _is_async_play(request) and not _is_cached_play(session, request)


def _reject_superseded(
    conn: socket.socket, slot: _AsyncPlay, pending_plays: dict
) -> None:
    """Cancel a replaced play, answer its client, and forget the slot.

    The response tells a headless caller its request was replaced (rather than
    failed), and cancelling the slot stops the download instead of finishing
    it for nothing.
    """
    slot.cancelled.set()
    # Serialise with the worker's progress lines on the same connection.
    with slot.send_lock:
        try:
            ipc.send_message(
                conn,
                {
                    "ok": False,
                    "error": "superseded by a newer play request",
                    "superseded": True,
                },
            )
        except OSError:
            pass  # client already gone; the worker is cancelled regardless
        try:
            conn.close()
        except OSError:
            pass
    pending_plays.pop(conn, None)


def _supersede_pending_plays(pending_plays: dict) -> None:
    """Cancel every background play: a newer selection supersedes them all."""
    for conn, slot in list(pending_plays.items()):
        _reject_superseded(conn, slot, pending_plays)


def _resolve_pending_plays(session, pending_plays: dict, generation: int = 0) -> None:
    """Start playback for finished downloads and reply to their clients.

    Runs on the main thread so player playback can pump. A slot from an older
    play generation is never committed: a newer selection already won.
    """
    for conn, slot in list(pending_plays.items()):
        if not slot.ready.is_set():
            continue
        if slot.cancelled.is_set() or slot.generation < generation:
            _reject_superseded(conn, slot, pending_plays)
            continue
        if slot.error is not None:
            response = {"ok": False, "error": str(slot.error)}
        elif slot.stream is None:
            response = {"ok": False, "error": "unknown error: stream not resolved"}
        else:
            try:
                session.commit_play(slot.stream)
                response = {"ok": True, "data": session.status()}
            except PlayerError as error:
                response = {"ok": False, "error": str(error)}
            except Exception as error:  # noqa: BLE001 — daemon boundary
                response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        try:
            ipc.send_message(slot.conn, response)
        except OSError:
            pass  # client disconnected mid-download; the track is cached regardless
        try:
            conn.close()
        except OSError:
            pass
        del pending_plays[conn]


class _AsyncDownload:
    """A standalone ``download`` running in the background.

    Like :class:`_AsyncPlay`, the slow network+download work runs off the
    serve loop (which keeps pumping the player); when the file is committed
    and recorded, the loop answers the requesting client and notifies
    subscribers so the TUI refreshes its Downloads tree.
    """

    def __init__(self, conn: socket.socket, request: dict[str, Any]) -> None:
        self.conn = conn
        self.request = request
        self.client: Any = None
        self.ready = threading.Event()
        self.error: Exception | None = None

    def progress(self, info: dict[str, Any]) -> None:
        """Stream progress to subscribers and the requesting client.

        The events hook feeds the TUI's prioritized status line; the client
        connection carries plain ``type: progress`` lines so the headless CLI
        (``send_play_request``) can show the same download live.
        """
        if self.client is not None:
            events = self.client.download_progress
            if events is not None:
                events(info)
        if info.get("status") != "downloading":
            return
        total = info.get("total_bytes") or info.get("total_bytes_estimate")
        downloaded = info.get("downloaded_bytes") or 0
        percent = round(downloaded / total * 100) if total else None
        try:
            payload = json.dumps({"type": "progress", "percent": percent}).encode()
            self.conn.sendall(payload + b"\n")
        except OSError:
            pass  # client gave up; keep downloading so the track is still cached


def _spawn_async_download(
    session: PlaybackSession, request: dict[str, Any], conn: socket.socket
) -> _AsyncDownload:
    """Start a background resolve+download; the loop replies when it finishes."""
    slot = _AsyncDownload(conn, request)
    slot.client = session.client
    threading.Thread(
        target=_download_worker,
        args=(session, request, slot),
        daemon=True,
        name="download",
    ).start()
    return slot


def _download_worker(
    session: PlaybackSession,
    request: dict[str, Any],
    slot: _AsyncDownload,
) -> None:
    """Thread body: resolve, download into the cache, pin and record the track."""
    video_id = request["video_id"]
    try:
        session.client.download(video_id, progress=slot.progress)
    except Exception as error:  # noqa: BLE001 — daemon boundary; report to client
        slot.error = error
    finally:
        slot.ready.set()


def _resolve_pending_downloads(
    session, pending_downloads: dict, subscribers: dict
) -> None:
    """Reply to finished background downloads and notify subscribers."""
    for conn, slot in list(pending_downloads.items()):
        if not slot.ready.is_set():
            continue
        if slot.error is not None:
            response = {"ok": False, "error": str(slot.error)}
        else:
            response = {"ok": True, "data": {"video_id": slot.request["video_id"]}}
            _push_event(subscribers, {"event": "downloads"})
        try:
            ipc.send_message(slot.conn, response)
        except OSError:
            pass  # client disconnected mid-download; the track is cached regardless
        try:
            conn.close()
        except OSError:
            pass
        del pending_downloads[conn]


def _serve(
    session: PlaybackSession,
    server: socket.socket,
    event_server: socket.socket,
    eof: threading.Event,
    stop: threading.Event,
    idle_timeout: float,
    media: Any | None = None,
    presence: Any | None = None,
) -> None:
    """Serve control requests and push state events until quit/idle/signal.

    One loop pumps the platform player, handles control requests, and
    fans state events out to subscribers. Push happens when the discrete
    state signature changes or as a coarse heartbeat, so a connected TUI gets
    fresh ``position`` without polling.
    """
    subscribers: dict[socket.socket, deque[bytes]] = {}
    pending_plays: dict[socket.socket, _AsyncPlay] = {}
    pending_downloads: dict[socket.socket, _AsyncDownload] = {}
    # Monotonic "user intent" counter. Every playback selection bumps it and
    # cancels older background plays, so a slow fetch can never override a
    # track the user picked afterwards.
    play_generation = 0
    last_signature: tuple | None = None
    last_heartbeat = time.monotonic()
    last_activity = time.monotonic()
    session.client.download_progress = _download_hook(subscribers)
    while not stop.is_set():
        # Only poll a subscriber for writability when it has pending bytes:
        # a connected socket is always writable, so selecting on it turns the
        # 20ms poll into a busy loop (100% CPU) for as long as a TUI is attached.
        readable, writable, _ = select.select(
            [server, event_server, *subscribers],
            [sock for sock, buffer in subscribers.items() if buffer],
            [],
            0.02,
        )
        for sock in readable:
            if sock is server:
                conn, _ = server.accept()
                # Bound the first read: a client that connects and sends
                # nothing must not pin the main thread in recv, which would
                # freeze the loop below (signals, other requests, playback).
                conn.settimeout(30)
                try:
                    request = ipc.recv_message(conn)
                except PlayerError:
                    conn.close()
                    continue  # malformed request; keep serving
                cmd = request.get("cmd")
                if _starts_or_replaces_playback(cmd, request):
                    # The user's latest selection wins: cancel every older
                    # fetch so it cannot commit (or report) over this one.
                    play_generation += 1
                    _supersede_pending_plays(pending_plays)
                    eof.clear()  # supersede any pending track-end
                if cmd == "download" and request.get("video_id"):
                    # Slow offline download: run off the event loop and reply
                    # (with progress streamed) when the file is on disk.
                    pending_downloads[conn] = _spawn_async_download(
                        session, request, conn
                    )
                    last_activity = time.monotonic()
                    continue
                if cmd == "play" and _should_async_play(session, request):
                    # Run the slow resolve+download off the event loop; the
                    # response is streamed back when playback actually starts.
                    # Cached tracks fall through and start synchronously below:
                    # offline downloads must never wait on a network fetch.
                    pending_plays[conn] = _spawn_async_play(
                        session, request, conn, generation=play_generation
                    )
                    last_activity = time.monotonic()
                    continue
                try:
                    response = handle_request(session, request, presence)
                    try:
                        ipc.send_message(conn, response)
                    except OSError:
                        pass  # client disconnected before reading the answer
                finally:
                    conn.close()
                # An offline download was removed; tell subscribers to refresh.
                if cmd == "remove_download" and response.get("ok"):
                    _push_event(subscribers, {"event": "downloads"})
                # A play request replaces the current track; drop any pending
                # track-end from the track it superseded, or the loop below
                # would auto-advance straight past what the user just played.
                if cmd == "play" and response.get("ok"):
                    eof.clear()
                last_activity = time.monotonic()
                if cmd == "quit":
                    return
            elif sock is event_server:
                conn, _ = event_server.accept()
                conn.setblocking(False)
                subscribers[conn] = deque()
                last_activity = time.monotonic()
            elif sock in subscribers:
                # Non-control senders send one subscribe line then go quiet;
                # read to notice a closed (or badly-behaved) connection.
                try:
                    data = sock.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    _drop_subscriber(sock, subscribers)
        for sock in writable:
            if sock in subscribers:
                with _subscriber_lock:
                    _flush_subscriber(sock, subscribers)
        # Start playback for any finished background downloads (main thread).
        _resolve_pending_plays(session, pending_plays, play_generation)
        # Reply to finished offline downloads and tell subscribers to refresh.
        _resolve_pending_downloads(session, pending_downloads, subscribers)
        if eof.is_set():
            eof.clear()
            try:
                session.on_track_end()
            except PlayerError:
                pass  # a failed auto-next must not kill the daemon
        status = session.status()
        signature = _status_signature(status)
        if signature != last_signature:
            last_signature = signature
            last_heartbeat = time.monotonic()
            _push(subscribers, status)
        elif time.monotonic() - last_heartbeat >= _HEARTBEAT:
            last_heartbeat = time.monotonic()
            _push(subscribers, status)
        if presence is not None:
            # Mirror the same snapshot the TUI sees; the manager no-ops when
            # the track/state did not change and throttles Discord writes.
            presence.tick(status)
        if _idle(
            session,
            subscribers,
            pending_plays,
            pending_downloads,
            last_activity,
            idle_timeout,
        ):
            return
        # MediaPlayer callbacks are delivered while the run loop is pumped;
        # drain them afterwards, then publish the resulting state. Draining
        # here (rather than inside the callback) keeps AVFoundation access on
        # the serve loop's thread and lets the handler return immediately.
        session.client.player.pump()
        if media is not None:
            play_generation, handled = _apply_media_commands(
                session, media, pending_plays, eof, play_generation
            )
            if handled:
                last_activity = time.monotonic()
            media.update(session.status())


def _status_signature(status: dict) -> tuple:
    """The discrete state signature: anything except position and duration."""
    track = status["track"]
    return (
        status["state"],
        track["video_id"] if track else None,
        status["queue"],
        status["volume"],
        status["muted"],
        status["loop"],
        status["auto_next"],
        status.get("auto_next_v2"),
        status.get("auto_next_v2_ready"),
        status.get("rating"),
    )


def _push_event(
    subscribers: dict[socket.socket, deque[bytes]], event: dict[str, Any]
) -> None:
    """Fan one non-status event (e.g. ``downloads`` refresh) to subscribers."""
    payload = json.dumps(event).encode() + b"\n"
    with _subscriber_lock:
        for conn, buffer in list(subscribers.items()):
            buffer.append(payload)
            if sum(len(chunk) for chunk in buffer) > _MAX_SUBSCRIBER_BYTES:
                _drop_subscriber(conn, subscribers)


def _push(subscribers: dict[socket.socket, deque[bytes]], status: dict) -> None:
    """Enqueue the current status as an event for every subscriber."""
    payload = json.dumps({"event": "state", "status": status}).encode() + b"\n"
    with _subscriber_lock:
        for conn, buffer in list(subscribers.items()):
            buffer.append(payload)
            if sum(len(chunk) for chunk in buffer) > _MAX_SUBSCRIBER_BYTES:
                _drop_subscriber(conn, subscribers)


def _flush_subscriber(
    conn: socket.socket, subscribers: dict[socket.socket, deque[bytes]]
) -> None:
    """Non-blockingly drain a subscriber's pending events; drop it when stuck.

    Caller must hold ``_subscriber_lock``: the check-then-pop loop is not
    atomic against worker-thread pushes, and concurrent ``send`` calls on the
    same socket would interleave bytes.
    """
    buffer = subscribers[conn]
    while buffer:
        chunk = buffer[0]
        try:
            sent = conn.send(chunk)
        except (BlockingIOError, ConnectionError, OSError):
            _drop_subscriber(conn, subscribers)
            return
        if sent == 0:
            _drop_subscriber(conn, subscribers)
            return
        if sent < len(chunk):
            buffer[0] = chunk[sent:]
            return
        buffer.popleft()


def _drop_subscriber(conn: socket.socket, subscribers: dict) -> None:
    """Remove and close a dead, slow, or unreadable subscriber.

    Caller must hold ``_subscriber_lock``.
    """
    if subscribers.pop(conn, None) is not None:
        try:
            conn.close()
        except OSError:
            pass


def _idle(
    session: PlaybackSession,
    subscribers: dict,
    pending_plays: dict,
    pending_downloads: dict,
    last_activity: float,
    idle_timeout: float,
) -> bool:
    """Whether to idle-exit: nothing playing, no subscribers, quiet for a while.

    Any background download in flight (play or offline) is still activity:
    let it finish and cache the track before the daemon exits itself.
    """
    if session.client.current is not None:
        return False
    if subscribers:
        return False
    if pending_plays:
        return False
    if pending_downloads:
        return False
    return time.monotonic() - last_activity > idle_timeout


if __name__ == "__main__":
    main()
