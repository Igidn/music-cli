"""Textual TUI orchestrator for music-cli: threading, state and playback control.

The TUI is a controller + view over the background playback daemon. All
transport and playback actions are sent over IPC (``ipc.send_request``) from
``@work(thread=True)`` workers so the UI never blocks; daemon push events on
the events socket drive all now-playing / progress / queue rendering. The
local ``MusicClient`` is kept only for stateless queries (search, library,
history, theme).
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable
from typing import ClassVar

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ActiveBinding, Screen
from textual.theme import Theme
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Footer, Input, Label, Select
from textual.worker import Worker, WorkerState

from music_cli import ipc
from music_cli.client import MusicClient
from music_cli.storage.state import (
    SETTING_AUTO_NEXT_V2,
    SETTING_THEME,
    PlayHistoryStore,
    SettingsStore,
)
from music_cli.yt.extract import PlaylistTrack
from music_cli.yt.lyrics import fetch_synced_lyrics
from music_cli.yt.playlists import LibraryPlaylist
from music_cli.yt.search import (
    ArtistNotFound,
    SearchFilter,
    SearchResult,
    YTmusicSearch,
    format_duration,
)

from .components import (
    AddToPlaylistRequested,
    FilterSelect,
    HistoryList,
    LibraryTree,
    NowPlaying,
    QueueAddRequested,
    QueueList,
    ResultsTable,
    SearchInput,
    TopBar,
)
from .screens.modals import AddToPlaylistScreen, ConfirmScreen, PlaylistNameScreen

SEARCH_FILTERS: list[tuple[str, SearchFilter | None]] = [
    ("All results", None),
    ("Songs", "songs"),
    ("Videos", "videos"),
    ("Albums", "albums"),
    ("Artists", "artists"),
    ("Playlists", "playlists"),
]

# GitHub Dark palette, as a switchable Textual theme.
GITHUB_THEME = Theme(
    name="github-dark",
    primary="#58a6ff",
    secondary="#7ee787",
    accent="#58a6ff",
    foreground="#c9d1d9",
    background="#0d1117",
    surface="#161b22",
    warning="#d29922",
    error="#f85149",
    dark=True,
    variables={
        "border": "#30363d",
        "border-blurred": "#21262d",
        "text-muted": "#8b949e",
        "accent-lighten-1": "#79c0ff",
        "surface-lighten-1": "#1c2128",
        "scrollbar": "#30363d",
        "scrollbar-hover": "#484f58",
        "scrollbar-active": "#58a6ff",
        "scrollbar-background": "#161b22",
        "scrollbar-background-hover": "#1c2128",
        "scrollbar-background-active": "#1c2128",
        "scrollbar-corner-color": "#0d1117",
    },
)

# The app's original palette, as a switchable Textual theme (the default).
# Other themes come from Textual's built-ins via Ctrl+P → "Theme".
MUSIC_CLI_THEME = Theme(
    name="music-cli",
    primary="#a78bfa",
    secondary="#67e8f9",
    accent="#a78bfa",
    foreground="#e2e8f0",
    background="#0d1117",
    surface="#141a24",
    warning="#fbbf24",
    error="#f87171",
    dark=True,
    variables={
        "border": "#2a3242",
        "border-blurred": "#232b3a",
        "text-muted": "#8a93a6",
        "accent-lighten-1": "#c4b5fd",
        # boost is transparent in most themes; surface-lighten-1 is what
        # theme.tcss uses for raised surfaces.
        "surface-lighten-1": "#1c2432",
        "scrollbar": "#3a4358",
        "scrollbar-hover": "#5b6580",
        "scrollbar-active": "#a78bfa",
        "scrollbar-background": "#141a24",
        "scrollbar-background-hover": "#1c2432",
        "scrollbar-background-active": "#1c2432",
        "scrollbar-corner-color": "#0d1117",
    },
)

_EVENTS_RECONNECT_SECS = 2.0
_DEFAULT_SOCKET_TIMEOUT = 0.5
# Playback downloads finish before the daemon answers its play/next request, and
# the daemon serves requests single-threaded (frozen during the download). The
# per-request IPC timeout must wait out a slow download or the TUI would flash
# "Playback failed" while the daemon is still fetching. Tracks on a slow link
# take minutes, so stay generous.
_PLAY_RPC_TIMEOUT = 600.0
# After this long with a play still in flight, hint that it is a slow download.
_SLOW_DOWNLOAD_HINT_SECS = 15.0


class MainScreen(Screen[None]):
    """Default screen with a footer sorted by key priority.

    Textual inherits the App-level `ctrl+q` system binding ahead of our
    subclass bindings and keeps its position, so it would always render as
    the *first* footer key. The Footer shows `active_bindings` in dict order,
    so sort here instead: keys listed in FOOTER_ORDER render in that order,
    and everything else (contextual pane keys) keeps its natural position
    ahead of them.
    """

    # Transport, playback modes, volume, track management, pane navigation,
    # then the two exits from lightest to heaviest: `q` detaches and keeps
    # the daemon playing, `ctrl+q` also stops it.
    FOOTER_ORDER: ClassVar[tuple[str, ...]] = (
        "slash",
        "space",
        "n",
        "alt+right",
        "alt+left",
        "a",
        "l",
        "minus",
        "plus",
        "m",
        "ctrl+d",
        "L",
        "D",
        "left",
        "right",
        "q",
        "ctrl+q",
    )

    @property
    def active_bindings(self) -> dict[str, ActiveBinding]:
        bindings = super().active_bindings
        rank = {key: index for index, key in enumerate(self.FOOTER_ORDER)}
        return dict(sorted(bindings.items(), key=lambda item: rank.get(item[0], -1)))


class MusicTUI(App[None]):
    """The music-cli terminal user interface."""

    CSS_PATH = "theme.tcss"
    TITLE = "music-cli"

    # Below this width the side panes (playlists, up next) are hidden so the
    # search results and now-playing bar keep the full terminal. The two panes
    # take ~70 columns plus margins, so below this the results table would be
    # too cramped to read.
    NARROW_WIDTH = 130
    HORIZONTAL_BREAKPOINTS: ClassVar = [(0, "-narrow"), (NARROW_WIDTH, "-wide")]

    PANE_NAV: ClassVar[dict[str, dict[str, str]]] = {
        "search-input": {
            "up": "results",
            "down": "results",
            "left": "playlist-pane",
            "right": "queue-pane",
        },
        "filter-select": {
            "down": "results",
            "left": "search-input",
            "right": "queue-pane",
        },
        "results": {"left": "playlist-pane", "right": "queue-pane"},
        "queue-pane": {"left": "results"},
        "library-tree": {"right": "results", "down": "history-pane"},
        "history-pane": {"right": "results", "up": "library-tree"},
    }

    # Footer display order is pinned by MainScreen.FOOTER_ORDER; this list is
    # grouped the same way (transport, modes, volume, track management, then
    # the exits) and is what actually handles the keys. `q` detaches and
    # keeps the daemon playing; `ctrl+q` is Textual's system quit, which our
    # binding shadows so it shows in the footer — on_unmount sends "stop"
    # unless we detached, making it the full "quit & stop".
    BINDINGS: ClassVar[list[Binding]] = [
        Binding("slash", "focus_search", "Search"),
        Binding("space", "toggle_playback", "Play/Pause"),
        Binding("n", "next_track", "Next"),
        Binding("alt+right", "seek_forward", "Seek +5s", key_display="alt+→"),
        Binding("alt+left", "seek_back", "Seek -5s", key_display="alt+←"),
        Binding("a", "toggle_auto_next", "Auto next"),
        Binding("l", "toggle_loop", "Loop"),
        Binding("minus", "volume_down", "Vol -"),
        Binding("plus", "volume_up", "Vol +"),
        Binding("m", "toggle_mute", "Mute"),
        Binding("s", "add_to_playlist", "Add to playlist"),
        Binding("ctrl+d", "download_track", "Download track"),
        Binding("L", "like_track", "Like"),
        Binding("D", "dislike_track", "Dislike"),
        Binding("G", "recommend_good", "Rec good"),
        Binding("B", "recommend_bad", "Rec bad"),
        Binding("q", "detach", "Quit"),
        Binding("ctrl+q", "quit", "Quit & stop", priority=True),
        Binding("escape", "focus_results", show=False),
        Binding("left", "pane_left", "Prev pane"),
        Binding("right", "pane_right", "Next pane"),
        Binding("up", "pane_up", "Pane up", show=False),
        Binding("down", "pane_down", "Pane down", show=False),
    ]

    def __init__(
        self,
        client: MusicClient | None = None,
        history_store: PlayHistoryStore | None = None,
        settings_store: SettingsStore | None = None,
        cookies: str | None = None,
    ) -> None:
        # Native ANSI colors let the TUI be truly transparent: surfaces styled
        # "ansi_default"/"transparent" emit no background escape, so the
        # terminal's own background/transparency compositor shows through.
        super().__init__(ansi_color=True)
        self.client = client or MusicClient()
        self._cookies = cookies
        self._history_store = history_store or PlayHistoryStore()
        self._settings_store = settings_store or SettingsStore()
        self._search_timer: Timer | None = None
        self._search_worker: Worker[list[SearchResult]] | None = None
        self._artist_tracks_worker: Worker[list[SearchResult]] | None = None
        self._library_worker: Worker[list[LibraryPlaylist]] | None = None
        self._playlist_workers: dict[str, Worker[list[PlaylistTrack]]] = {}
        self._library_playlists: list[LibraryPlaylist] = []
        # Reflect-the-daemon state; the daemon owns the truth and pushes it.
        self._current_video_id: str | None = None
        self._current_title = ""
        self._current_artists: tuple[str, ...] = ()
        self._pending_play: str | None = None
        self._play_worker: Worker[dict] | None = None
        self._next_pending = False
        self._next_worker: Worker[dict] | None = None
        # While a download is live the status line must keep showing it;
        # the state heartbeat's "Playing" label must not clobber it.
        self._download_status: str | None = None
        # Guard to ensure _download_status is cleared when a new track actually
        # starts playing (safety net against a stray "downloading 100%" event
        # where the matching "finished" never arrives).
        self._download_track_id: str | None = None
        self._auto_next = True
        self._auto_next_v2 = False
        self._auto_next_v2_ready = False
        # Sticky for the session: once v2 has been enabled (from the CLI),
        # the single Auto button/key belongs to v2 for the rest of the
        # session — toggling v2 off shows a greyed "Auto-next v2" button
        # rather than reverting the button to classic "Auto".
        self._auto_v2_mode = False
        self._rating: str | None = None
        self._loop_enabled = False
        self._volume = 80
        self._muted = False
        # (video_id, score) signature per queue entry (see the refresh gate).
        self._queue_video_ids: tuple[tuple[object, object], ...] = ()
        self._history_track_id: str | None = None
        self._lyrics_video_id: str | None = None
        # History-aware directional focus: maps widget_id -> {direction: origin_id}.
        # Records the last widget we entered from each direction, so pressing the
        # opposite direction returns along the same path rather than the static default.
        self._focus_history: dict[str, dict[str, str]] = {}
        # Set by action_detach: quit the TUI without stopping the daemon.
        self._detach = False
        # A raw socket for daemon push events; None until we've connected.
        self._events_socket: socket.socket | None = None
        self._events_thread: threading.Thread | None = None
        self._events_lock = threading.Lock()
        self.register_theme(GITHUB_THEME)
        self.register_theme(MUSIC_CLI_THEME)
        saved_theme = self._settings_store.get(SETTING_THEME)
        self.theme = (
            saved_theme
            if saved_theme in self.available_themes
            else MUSIC_CLI_THEME.name
        )

    def watch_theme(self, theme_name: str) -> None:
        """Persist the palette-chosen theme (Ctrl+P → Theme) across restarts."""
        self._settings_store.set(SETTING_THEME, theme_name)
        if self._is_mounted:
            now_playing = self.query_one(NowPlaying)
            now_playing._apply_theme()
            now_playing.refresh()

    def get_default_screen(self) -> Screen[None]:
        """Use the footer-sorted screen as the main screen."""
        return MainScreen(id="_default")

    def on_mount(self) -> None:
        self.query_one("#search-input", Input).focus()
        if self.client.library.authenticated:
            self._library_worker = self.library_worker()
        else:
            self.query_one(LibraryTree).set_unavailable(
                "Sign in to browse your playlists\n"
                "(run 'music-cli login' in a terminal, or pass --cookies)"
            )
        self._refresh_history()
        self._start_events_thread()
        self.init_status_worker()

    def _start_events_thread(self) -> None:
        """Subscribe to daemon push events on a background thread.

        The worker reconnects with a short backoff when the connection drops
        (daemon restart), and drains as it exits with the app.
        """
        with self._events_lock:
            if self._events_thread is not None and self._events_thread.is_alive():
                return
            self._events_thread = threading.Thread(
                target=self._events_worker, name="tui-events", daemon=True
            )
            self._events_thread.start()

    def _events_worker(self) -> None:
        while self.is_running:
            try:
                with self._open_events_socket() as conn:
                    ipc.send_message(conn, {"cmd": "subscribe"})
                    self._read_events(conn)
            except OSError:
                pass  # daemon not up / socket dropped; back off and retry
            finally:
                self._clear_events_socket()
            if self.is_running:
                time.sleep(_EVENTS_RECONNECT_SECS)

    def _open_events_socket(self) -> socket.socket:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.connect(str(ipc.events_socket_path()))
        except OSError:
            conn.close()
            raise
        with self._events_lock:
            self._events_socket = conn
        return conn

    def _clear_events_socket(self) -> None:
        with self._events_lock:
            if self._events_socket is not None:
                try:
                    self._events_socket.close()
                except OSError:
                    pass
                self._events_socket = None

    def _read_events(self, conn: socket.socket) -> None:
        conn.settimeout(_DEFAULT_SOCKET_TIMEOUT)
        buffer = b""
        while self.is_running:
            try:
                data = conn.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            if not data:
                return
            buffer += data
            while b"\n" in buffer:
                line, _, buffer = buffer.partition(b"\n")
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("event") == "state":
                    status = event.get("status")
                    if status is not None:
                        self.call_from_thread(self._render_status, status)
                elif event.get("event") == "downloads":
                    self.call_from_thread(self._refresh_downloads)
                elif event.get("event") == "download":
                    if event.get("finished"):
                        self._download_status = None
                        continue
                    percent = event.get("percent")
                    downloaded = event.get("downloaded")
                    size = f" {_fmt_bytes(downloaded)}" if downloaded else ""
                    self._download_status = (
                        f"Downloading… {percent}%{size}"
                        if percent is not None
                        else f"Downloading…{size}"
                    )
                    self.call_from_thread(self.set_status, self._download_status)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide the detach binding while the search input holds the focus.

        `q` must type a literal "q" into search, not quit; ctrl+q stays
        available everywhere.
        """
        if action == "detach":
            search = self.query("#search-input")
            return not (search and self.focused is search.first())
        if action == "add_to_playlist":
            # The focused pane exposes `s` for its selected row; this fallback
            # targets the current track when no row is selected (for example,
            # an empty results table).
            return (
                self.client.library.authenticated and self._current_video_id is not None
            )
        return True

    def action_add_to_playlist(self) -> None:
        """Add the track shown in the now-playing bar to a playlist."""
        if self._current_video_id is None:
            return
        self.post_message(
            AddToPlaylistRequested(
                self._current_video_id,
                self._current_title,
                self._current_artists,
            )
        )

    def action_detach(self) -> None:
        """Quit the TUI and leave the daemon playing in the background.

        The daemon owns playback, not this UI, so the queue survives for the
        CLI or the next TUI session; it idles out on its own once drained.
        """
        self._detach = True
        self.exit()

    def on_unmount(self) -> None:
        self._clear_events_socket()
        if self._search_timer is not None:
            self._search_timer.stop()
        # Full quit (ctrl+q, Textual's built-in binding) stops playback
        # best-effort; the daemon stays alive and idles out on its own. Detach
        # (q) skips this so the queue survives. Never blocks on a dead daemon.
        if not self._detach:
            try:
                ipc.send_request({"cmd": "stop"}, timeout=_EVENTS_RECONNECT_SECS)
            except Exception:  # noqa: BLE001, S110 — shutdown must never raise
                pass
        self.client.close()
        self._history_store.close()
        self._settings_store.close()

    def compose(self) -> ComposeResult:
        yield TopBar()
        with Horizontal(id="body"):
            with Vertical(id="playlist-pane"):
                yield LibraryTree("Library", id="library-tree")
                yield HistoryList(id="history-pane")
            with Vertical(id="results-pane"):
                with Horizontal(id="search-box"):
                    yield SearchInput(
                        placeholder="Search songs, artists, albums…",
                        id="search-input",
                        select_on_focus=False,
                    )
                    yield FilterSelect(
                        [
                            (label, index)
                            for index, (label, _) in enumerate(SEARCH_FILTERS)
                        ],
                        prompt="Filter",
                        value=0,
                        compact=True,
                        id="filter-select",
                    )
                yield ResultsTable(
                    zebra_stripes=True,
                    cursor_type="row",
                    show_row_labels=False,
                    cell_padding=1,
                    id="results",
                )
            yield QueueList(id="queue-pane")
        yield NowPlaying(id="now-playing")
        yield Footer()

    @on(Input.Changed, "#search-input")
    def _on_query_changed(self, event: Input.Changed) -> None:
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None
        query = event.value.strip()
        if not query:
            self._cancel_search()
            self.query_one(ResultsTable).set_results([])
            self.query_one(NowPlaying).set_status("Ready — type to search")
            return
        self._search_timer = self.set_timer(0.4, lambda: self._start_search(query))

    @on(Input.Submitted, "#search-input")
    def _on_query_submitted(self, event: Input.Submitted) -> None:
        query = event.value.strip()
        if query:
            self._start_search(query)

    @on(Select.Changed, "#filter-select")
    def _on_filter_changed(self, event: Select.Changed) -> None:
        query = self.query_one("#search-input", Input).value.strip()
        if query:
            self._start_search(query)

    def _cancel_search(self) -> None:
        if self._search_worker is not None and self._search_worker.is_running:
            self._search_worker.cancel()
        self._search_worker = None
        self._cancel_artist_tracks()

    def _start_search(self, query: str) -> None:
        # The debounced timer can fire while the app is shutting down (its
        # callback is queued on the pump even after Timer.stop), and the DOM is
        # gone by then — bail out instead of raising NoMatches from set_status.
        if not self.screen_stack:
            return
        self._cancel_search()

        # Detect artist: query syntax
        artist_name, track_query = YTmusicSearch.parse_artist_query(query)
        if artist_name and not track_query:
            # artist:"name" only — fetch the artist's top tracks
            self.set_status(f"Looking up artist “{artist_name}”…")
            self._artist_tracks_worker = self.run_artist_tracks(artist_name)
            return

        if artist_name and track_query:
            # artist:"name" track — combine for a normal search
            query = f"{artist_name} {track_query}"

        self.set_status(f"Searching for “{query}”…")
        filter = SEARCH_FILTERS[self.query_one("#filter-select", Select).value][1]
        self._search_worker = self.run_search(query, filter)

    def _cancel_artist_tracks(self) -> None:
        if (
            self._artist_tracks_worker is not None
            and self._artist_tracks_worker.is_running
        ):
            self._artist_tracks_worker.cancel()
        self._artist_tracks_worker = None

    @work(thread=True, exit_on_error=False)
    def run_search(self, query: str, filter: SearchFilter | None) -> list[SearchResult]:
        return self.client.search(query, filter=filter)

    @work(thread=True, exit_on_error=False)
    def run_artist_tracks(self, name: str) -> list[SearchResult]:
        """Find an artist by name and return their top tracks."""
        return self.client.search_api.get_artist_tracks_by_name(name)

    @work(thread=True, exit_on_error=False)
    def run_artist_tracks_by_id(self, browse_id: str) -> list[SearchResult]:
        """Fetch an artist's top tracks by their browse ID."""
        return self.client.search_api.get_artist_tracks(browse_id)

    @on(Worker.StateChanged)
    def _on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        worker = event.worker
        # Check the event's state, not the worker's current one: a fast worker
        # can queue PENDING/RUNNING/SUCCESS before the UI drains them, and by
        # then every message would appear to be the finished one, running the
        # handler several times for the same worker.
        if event.state not in (
            WorkerState.CANCELLED,
            WorkerState.ERROR,
            WorkerState.SUCCESS,
        ):
            return
        # A background worker (e.g. the lyric fetch) can finish after the app
        # has started tearing down; its handler must not touch the widgets then.
        if not self.is_running:
            return
        handlers = {
            "run_search": self._on_search_finished,
            "run_artist_tracks": self._on_artist_tracks_fetched,
            "run_artist_tracks_by_id": self._on_artist_tracks_fetched,
            "rpc_worker": self._on_rpc_finished,
            "play_rpc_worker": self._on_rpc_finished,
            "next_rpc_worker": self._on_rpc_finished,
            "state_worker": self._on_state_finished,
            "download_worker": self._on_download_finished,
            "init_status_worker": self._on_init_status_finished,
            "lyric_worker": self._on_lyric_fetched,
            "library_worker": self._on_library_fetched,
            "playlist_tracks_worker": self._on_playlist_tracks_fetched,
            "playlist_mutation_worker": self._on_playlist_mutation_finished,
        }
        handler = handlers.get(worker.name)
        if handler is not None:
            handler(worker)

    def _on_search_finished(self, worker: Worker[list[SearchResult]]) -> None:
        if worker is not self._search_worker:
            return
        if worker.state is WorkerState.SUCCESS:
            results = worker.result or []
            self.query_one(ResultsTable).set_results(results)
            self.set_status(f"{len(results)} results" if results else "No results")
        else:
            self.set_status("Search failed")
            self.notify(
                f"Search failed: {worker.error}", title="Search", severity="error"
            )

    def _on_artist_tracks_fetched(self, worker: Worker[list[SearchResult]]) -> None:
        if worker is not self._artist_tracks_worker:
            return
        self._artist_tracks_worker = None
        if worker.state is WorkerState.SUCCESS:
            results = worker.result or []
            self.query_one(ResultsTable).set_results(results)
            self.set_status(f"{len(results)} tracks" if results else "No tracks found")
        else:
            err = worker.error
            if isinstance(err, ArtistNotFound):
                self.set_status(f"Artist not found: {err}")
            else:
                self.set_status("Failed to load artist tracks")
                self.notify(
                    f"Failed to load artist tracks: {err}",
                    title="Search",
                    severity="error",
                )

    @work(thread=True, exit_on_error=False)
    def rpc_worker(self, request: object, timeout: float = 30.0) -> dict:
        return ipc.send_request(request, timeout=timeout)

    @work(thread=True, exit_on_error=False)
    def play_rpc_worker(self, request: dict, timeout: float = 1200.0) -> dict:
        return ipc.send_play_request(request, timeout=timeout)

    @work(thread=True, exit_on_error=False)
    def next_rpc_worker(self, request: dict, timeout: float = 1200.0) -> dict:
        return ipc.send_play_request(request, timeout=timeout)

    @work(thread=True, exit_on_error=False)
    def state_worker(self, request: object) -> dict:
        return ipc.send_request(request)

    @work(thread=True, exit_on_error=False)
    def download_worker(self, request: dict) -> dict:
        return ipc.send_play_request(request)

    @work(thread=True, exit_on_error=False)
    def lyric_worker(
        self,
        video_id: str,
        title: str,
        artists: tuple[str, ...],
        duration: float | None,
    ) -> list[tuple[float, str]]:
        return fetch_synced_lyrics(title, artists, duration or None)

    @work(thread=True, exit_on_error=False)
    def init_status_worker(self) -> dict:
        try:
            ipc.ensure_daemon(self._cookies)
        except Exception:  # noqa: BLE001, S110 — no daemon yet; status reports it
            pass
        try:
            return ipc.send_request({"cmd": "status"})
        except Exception as error:  # noqa: BLE001 — surface as a status line
            return {"ok": False, "error": str(error)}

    def _on_init_status_finished(self, worker: Worker[dict]) -> None:
        if worker.state is WorkerState.SUCCESS:
            response = worker.result or {}
            if response.get("ok"):
                status = response["data"]
                self._render_status(status)
                return
            self.set_status(f"Daemon unavailable: {response.get('error')}")
        else:
            self.set_status("Daemon unavailable")

    def _on_lyric_fetched(self, worker: Worker[list[tuple[float, str]]]) -> None:
        if worker.state is WorkerState.SUCCESS:
            self.query_one(NowPlaying).set_lyrics(worker.result or [])

    def _show_last_track_paused(self) -> None:
        """Show the most recently played track, without playing it."""
        track = self._history_store.most_recent()
        if track is not None:
            self.query_one(NowPlaying).set_track(
                track.title, " • ".join(track.artists), track.duration
            )
            self.query_one(NowPlaying).set_paused(True)
        else:
            self.query_one(NowPlaying).clear_track()

    def _on_rpc_finished(self, worker: Worker[dict]) -> None:
        # Only the play request itself clears the play guard: an unrelated RPC
        # (toggle, seek, …) settling mid-download must not, or the stale track's
        # heartbeat would slip back into the bar and transport actions would
        # hit the track the pending play is replacing.
        if worker.name == "play_rpc_worker":
            if worker is not self._play_worker:
                # A newer selection replaced this play; its result is stale and
                # must not render over the track the user picked afterwards.
                return
            self._play_worker = None
            self._pending_play = None
        if worker.name == "next_rpc_worker":
            if worker is not self._next_worker:
                return  # superseded by a newer play/next
            self._next_worker = None
            self._next_pending = False
        if worker.state is WorkerState.SUCCESS:
            response = worker.result or {}
            if response.get("superseded"):
                # The daemon cancelled this fetch for a newer selection; the
                # request that replaced it owns the status line.
                return
            if response.get("ok"):
                self._render_status(response.get("data"))
            else:
                err = response.get("error") or "unknown error"
                self.set_status("Playback failed")
                self.notify(
                    f"Playback failed: {err}",
                    title="Playback",
                    severity="error",
                )
        else:
            self.set_status("Playback failed")

    def _on_state_finished(self, worker: Worker[dict]) -> None:
        if worker.state is not WorkerState.SUCCESS:
            self.notify(
                f"Settings update failed: {worker.error}",
                title="Settings",
                severity="warning",
            )
            return
        response = worker.result or {}
        if not response.get("ok"):
            self.notify(
                f"Settings update failed: {response.get('error')}",
                title="Settings",
                severity="warning",
            )
            return
        data = response.get("data") or {}
        now_playing = self.query_one(NowPlaying)
        if "volume" in data:
            self._volume = int(data["volume"])
            now_playing.set_volume(self._volume, self._muted)
        if "mute" in data:
            self._muted = bool(data["mute"])
            now_playing.set_volume(self._volume, self._muted)
        if "auto_next" in data:
            self._auto_next = bool(data["auto_next"])
            now_playing.set_modes(
                self._auto_next,
                self._loop_enabled,
                auto_next_v2=self._auto_next_v2,
                auto_v2_mode=self._auto_v2_mode,
            )
        if "loop" in data:
            self._loop_enabled = bool(data["loop"])
            now_playing.set_modes(
                self._auto_next,
                self._loop_enabled,
                auto_next_v2=self._auto_next_v2,
                auto_v2_mode=self._auto_v2_mode,
            )
        if "rating" in data or "auto_next_v2_enabled" in data:
            # feedback reply: {video_id, rating, recommendation?,
            # auto_next_v2_enabled}
            rating = data.get("rating")
            self._rating = rating if isinstance(rating, str) else None
            now_playing.set_rating(self._rating)
            recommendation = data.get("recommendation")
            if recommendation == "rec_good":
                message = "Recommendation marked good"
            elif recommendation == "rec_bad":
                message = "Recommendation marked bad"
            elif rating == "like":
                message = "Liked"
            elif rating == "dislike":
                message = "Disliked"
            else:
                message = "Rating cleared"
            if not data.get("auto_next_v2_enabled"):
                message += " — auto-next-v2 is off, enable with `music-cli auto-next-v2 enable`"
            self.set_status(message)
        if "enabled" in data and "model_ready" in data:
            # auto_next_v2_reload reply: {enabled, model_ready, indexed,
            # auto_next?} — the daemon also reports the classic switch,
            # which it turns off when v2 is enabled.
            self._auto_next_v2 = bool(data["enabled"])
            self._auto_next_v2_ready = bool(data["model_ready"])
            if "auto_next" in data:
                self._auto_next = bool(data["auto_next"])
            if self._auto_next_v2:
                self._auto_v2_mode = True
            now_playing.set_modes(
                self._auto_next,
                self._loop_enabled,
                auto_next_v2=self._auto_next_v2,
                auto_v2_mode=self._auto_v2_mode,
            )
            self.set_status(
                "Auto-next v2 on" if self._auto_next_v2 else "Auto-next v2 off"
            )

    def _on_download_finished(self, worker: Worker[dict]) -> None:
        """A download request settled: refresh the list and clear progress."""
        self._download_status = None
        if worker.state is not WorkerState.SUCCESS:
            self.set_status("Download failed")
            self.notify(
                f"Download failed: {worker.error}",
                title="Download",
                severity="error",
            )
            return
        response = worker.result or {}
        if not response.get("ok"):
            self.set_status("Download failed")
            self.notify(
                f"Download failed: {response.get('error')}",
                title="Download",
                severity="error",
            )
            return
        self._refresh_downloads()
        self.set_status("Download ready")

    def _render_status(self, status: dict) -> None:
        now_playing = self.query_one(NowPlaying)
        track = status.get("track")
        # If a download progress event got stuck (e.g. a "downloading 100%"
        # without a matching "finished"), clear it when a new track starts
        # playing so the status bar shows the correct state label.
        if track is not None and self._download_track_id != track.get("video_id"):
            self._download_status = None
        if track is not None:
            self._download_track_id = track.get("video_id")
        # While a play request is in flight (_pending_play), a per-track push can
        # arrive for a different track than the one we asked for — the up-next
        # head auto-advancing, or a stale heartbeat of the previous track. Show
        # the requested target, not those transient frames.
        holds_target = not (
            track is not None
            and self._pending_play
            and track["video_id"] != self._pending_play
        )
        if holds_target:
            had_current = self._current_video_id is not None
            self._current_video_id = track["video_id"] if track else None
            self._current_title = track["title"] if track else ""
            self._current_artists = tuple(track.get("artists") or []) if track else ()
            if (self._current_video_id is not None) != had_current:
                self.refresh_bindings()
            if track is None:
                self._show_last_track_paused()
            else:
                now_playing.set_track(
                    track["title"],
                    ", ".join(track.get("artists") or []) or "Unknown artist",
                    track.get("duration"),
                )
                if track["video_id"] != self._history_track_id:
                    self._history_track_id = track["video_id"]
                    self._refresh_history()
                if track["video_id"] != self._lyrics_video_id:
                    self._lyrics_video_id = track["video_id"]
                    self.lyric_worker(
                        track["video_id"],
                        track["title"],
                        tuple(track.get("artists") or []),
                        track.get("duration"),
                    )
        state = status.get("state")
        # While a play/next is resolving, keep the "Resolving stream…" status:
        # the pushed frames describe the stale track, not the pending one.
        if (
            self._download_status is None
            and self._pending_play is None
            and not self._next_pending
        ):
            if state == "stopped" or track is None:
                self.set_status("Ready")
            else:
                self.set_status("Playing" if state == "playing" else "Paused")
        now_playing.set_progress(
            status.get("position", 0.0), status.get("duration") or 0.0
        )
        if track is not None:
            now_playing.set_paused(state == "paused")
        self._volume = int(status.get("volume", self._volume))
        self._muted = bool(status.get("muted", self._muted))
        now_playing.set_volume(self._volume, self._muted)
        self._auto_next = bool(status.get("auto_next", self._auto_next))
        self._auto_next_v2 = bool(status.get("auto_next_v2", self._auto_next_v2))
        self._auto_next_v2_ready = bool(
            status.get("auto_next_v2_ready", self._auto_next_v2_ready)
        )
        if self._auto_next_v2:
            self._auto_v2_mode = True
        rating = status.get("rating", self._rating)
        self._rating = rating if isinstance(rating, str) else None
        now_playing.set_rating(self._rating)
        track_score = track.get("auto_next_v2_score") if track else None
        now_playing.set_score(
            track_score
            if isinstance(track_score, (int, float))
            and not isinstance(track_score, bool)
            else None
        )
        self._loop_enabled = bool(status.get("loop", self._loop_enabled))
        now_playing.set_modes(
            self._auto_next,
            self._loop_enabled,
            auto_next_v2=self._auto_next_v2,
            auto_v2_mode=self._auto_v2_mode,
        )
        self._refresh_queue_from_status(status.get("queue") or [])

    def _refresh_queue_from_status(self, queue: list[dict]) -> None:
        # Include scores in the signature: a re-rank that only changes
        # scores (same order) must still repaint the panel.
        signature = tuple(
            (entry.get("video_id"), entry.get("score")) for entry in queue
        )
        if signature == self._queue_video_ids:
            return
        self._queue_video_ids = signature
        tracks = [self._queue_track(entry) for entry in queue]
        self.query_one(QueueList).set_tracks(tracks)
        self.query_one("#queue-count", Label).update(
            f"{len(tracks)} up next" if tracks else ""
        )

    @staticmethod
    def _queue_track(entry: dict) -> PlaylistTrack:
        score = entry.get("score")
        return PlaylistTrack(
            video_id=entry.get("video_id", ""),
            title=entry.get("title", "Unknown track"),
            artists=list(entry.get("artists") or []),
            duration=format_duration(entry.get("duration")),
            score=score
            if isinstance(score, (int, float)) and not isinstance(score, bool)
            else None,
        )

    @on(ResultsTable.RowSelected)
    def _on_result_selected(self, event: ResultsTable.RowSelected) -> None:
        result = self.query_one(ResultsTable).selected_result()
        if result is not None:
            self.play_result(result)

    def play_result(self, result: SearchResult) -> None:
        if result.result_type == "artist" and result.browse_id:
            # Fetch and display the artist's tracks.
            self._show_artist_tracks(result.browse_id, result.title)
        elif result.video_id:
            self._start_play(
                result.video_id,
                result.title,
                result.subtitle,
                {"cmd": "play", "video_id": result.video_id, "title": result.title},
            )
        elif result.result_type == "album" and result.browse_id:
            # Album rows carry a browse id, not a video id: the daemon
            # fetches the album's track list and queues the remainder.
            self._start_play(
                result.browse_id,
                result.title,
                result.subtitle,
                {"cmd": "play", "album_id": result.browse_id},
            )
        elif result.result_type == "playlist" and result.browse_id:
            self._start_play(
                result.browse_id,
                result.title,
                result.subtitle,
                {"cmd": "play", "playlist_id": result.browse_id},
            )
        else:
            self.notify(
                f"{result.type_label} results can't be played directly",
                title="Playback",
                severity="warning",
            )

    def _show_artist_tracks(self, browse_id: str, name: str) -> None:
        """Fetch an artist's tracks and display them in the results table.

        Sets the search bar to ``artist:"name"`` and launches a background
        worker to fetch the artist's top tracks.
        """
        # Set the search bar to reflect the artist query.
        # Setting value triggers _on_query_changed which starts a timer;
        # stop it before the cancel calls so the timer doesn't restart a
        # search over the top of the correct worker.
        search = self.query_one("#search-input", Input)
        search.value = f'artist:"{name}"'
        search.cursor_position = len(search.value)
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None

        self._cancel_search()
        self._cancel_artist_tracks()
        self.set_status(f"Loading tracks for “{name}”…")
        self._artist_tracks_worker = self.run_artist_tracks_by_id(browse_id)

    def play_video(self, video_id: str, title: str, subtitle: str = "") -> None:
        """Play a bare video id (used to resume the last played track)."""
        self._start_play(
            video_id,
            title,
            subtitle,
            {"cmd": "play", "video_id": video_id, "title": title},
        )

    # QueueList.Selected and HistoryList.Selected are the same inherited
    # ListView.Selected class: scope each handler by selector or a selection
    # in one list would fire a play for the same row in the other.
    @on(QueueList.Selected, "#queue-pane")
    def _on_queue_selected(self, event: QueueList.Selected) -> None:
        track = self.query_one(QueueList).track_at(event.index)
        if track is None:
            return
        self._start_play(
            track.video_id,
            track.title,
            " • ".join(track.artists),
            {"cmd": "play", "queue_index": event.index},
        )

    @on(HistoryList.Selected, "#history-pane")
    def _on_history_selected(self, event: HistoryList.Selected) -> None:
        track = self.query_one(HistoryList).track_at(event.index)
        if track is None:
            return
        self._start_play(
            track.video_id,
            track.title,
            " • ".join(track.artists),
            {"cmd": "play", "video_id": track.video_id, "title": track.title},
        )

    @on(LibraryTree.TrackActivated)
    def _on_playlist_track_activated(self, message: LibraryTree.TrackActivated) -> None:
        track = message.track
        self._start_play(
            track.video_id,
            track.title,
            " • ".join(track.artists),
            {
                "cmd": "play",
                "playlist_id": message.playlist_id,
                "playlist_index": message.index,
            },
        )

    @on(LibraryTree.DownloadsExpandRequested)
    def _on_downloads_expand(
        self, message: LibraryTree.DownloadsExpandRequested
    ) -> None:
        self.query_one(LibraryTree).show_downloads(self.client.downloads.recent())

    @on(LibraryTree.DownloadActivated)
    def _on_download_activated(self, message: LibraryTree.DownloadActivated) -> None:
        track = message.track
        self._start_play(
            track.video_id,
            track.title,
            " • ".join(track.artists),
            {
                "cmd": "play",
                "video_id": track.video_id,
                "title": track.title,
                "from_downloads": True,
            },
        )

    @on(LibraryTree.DownloadRemoveRequested)
    def _on_download_remove(self, message: LibraryTree.DownloadRemoveRequested) -> None:
        track = message.track
        self.push_screen(
            ConfirmScreen(f"Remove “{track.title}” from your downloads?"),
            lambda confirmed: self._remove_download(
                track.video_id, track.title, confirmed
            ),
        )

    def _remove_download(
        self, video_id: str, title: str, confirmed: bool | None
    ) -> None:
        if not confirmed:
            return
        self.rpc_worker({"cmd": "remove_download", "video_id": video_id})
        self.set_status(f"Removed “{title}” from downloads")

    def _start_play(
        self, video_id: str, title: str, subtitle: str, request: dict
    ) -> None:
        """Send one play request, skipping duplicates already on or in flight."""
        if video_id == self._pending_play:
            return
        # Re-selecting the loaded track while another request is in flight is
        # a real choice (revert), so only ignore a click on the current track
        # when nothing else is pending.
        idle = self._play_worker is None and self._next_worker is None
        if video_id == self._current_video_id and idle:
            return
        # The new selection outranks an in-flight next: stop the UI from
        # waiting on (or rendering) that older response.
        if self._next_worker is not None:
            self._next_worker = None
            self._next_pending = False
        self._pending_play = video_id
        self.query_one(NowPlaying).set_track(title, subtitle)
        self.set_status("Resolving stream…")
        # A download on a slow connection can take minutes; match the IPC timeout
        # to it and hint the cause, so it reads as a slow fetch rather than a
        # hang that "Playback failed" would mislabel.
        self.set_timer(
            _SLOW_DOWNLOAD_HINT_SECS, lambda: self._hint_slow_download(video_id)
        )
        self._play_worker = self.play_rpc_worker(request, timeout=_PLAY_RPC_TIMEOUT)

    def _hint_slow_download(self, video_id: str) -> None:
        """Nudge the status line when a play is still downloading after a while."""
        if self._pending_play == video_id:
            self.set_status("Downloading… may take a while on a slow connection")

    def _refresh_history(self) -> None:
        self.query_one(HistoryList).set_tracks(self._history_store.recent(15))

    def _refresh_downloads(self) -> None:
        """Refresh the Downloads pseudo-playlist node from the local index."""
        tree = self.query_one(LibraryTree)
        tracks = self.client.downloads.recent()
        if tree.downloads_loaded:
            tree.show_downloads(tracks)
        else:
            tree.update_downloads_count(len(tracks))
        self._downloads_loaded = tree.downloads_loaded

    @work(thread=True, exit_on_error=False)
    def library_worker(self) -> list[LibraryPlaylist]:
        return self.client.library.playlists()

    def _on_library_fetched(self, worker: Worker[list[LibraryPlaylist]]) -> None:
        if worker is not self._library_worker:
            return
        if worker.state is WorkerState.SUCCESS:
            self._library_playlists = worker.result or []
            self.query_one(LibraryTree).set_playlists(self._library_playlists)
        else:
            self.query_one(LibraryTree).set_unavailable(
                "Couldn't load library playlists\n"
                "(run 'music-cli login' if your sign-in expired)"
            )
            self.notify(
                f"Could not load library playlists: {worker.error}",
                title="Playlists",
                severity="warning",
            )

    @on(LibraryTree.PlaylistExpandRequested)
    def _on_playlist_expand_requested(
        self, message: LibraryTree.PlaylistExpandRequested
    ) -> None:
        """Expand a playlist node and lazily fetch its tracks."""
        message.node.remove_children()
        message.node.add_leaf("Loading…")
        message.node.expand()
        self._playlist_workers[message.playlist_id] = self.playlist_tracks_worker(
            message.playlist_id
        )

    @work(thread=True, exit_on_error=False)
    def playlist_tracks_worker(self, playlist_id: str) -> list[PlaylistTrack]:
        return self.client.library.tracks(playlist_id)

    def _on_playlist_tracks_fetched(self, worker: Worker[list[PlaylistTrack]]) -> None:
        for playlist_id, pending in self._playlist_workers.items():
            if pending is worker:
                del self._playlist_workers[playlist_id]
                break
        else:
            return
        if worker.state is WorkerState.SUCCESS:
            self.query_one(LibraryTree).show_tracks(playlist_id, worker.result or [])
        else:
            self.query_one(LibraryTree).fail_playlist(playlist_id)
            self.notify(
                f"Could not load playlist: {worker.error}",
                title="Playlists",
                severity="warning",
            )

    @on(AddToPlaylistRequested)
    def _on_add_to_playlist_requested(self, message: AddToPlaylistRequested) -> None:
        self.push_screen(
            AddToPlaylistScreen(self._library_playlists, message.title),
            lambda selected: self._add_to_playlists(message.video_id, selected),
        )

    @on(QueueAddRequested)
    def _on_queue_add_requested(self, message: QueueAddRequested) -> None:
        """ctrl+n anywhere a track is selected: that track plays next."""
        self.rpc_worker(
            {
                "cmd": "queue_add",
                "video_id": message.video_id,
                "title": message.title,
            }
        )
        self.set_status(f"Queued next: {message.title}")

    def _add_to_playlists(self, video_id: str, selected: set[str] | None) -> None:
        if not selected:
            return
        self.playlist_mutation_worker(lambda: self._do_add(video_id, set(selected)))

    def _do_add(self, video_id: str, playlist_ids: set[str]) -> str:
        for playlist_id in playlist_ids:
            self.client.library.add_tracks(playlist_id, [video_id])
        count = len(playlist_ids)
        return f"Added to {count} playlist{'s' if count > 1 else ''}"

    @on(LibraryTree.TrackRemoveRequested)
    def _on_track_remove_requested(
        self, message: LibraryTree.TrackRemoveRequested
    ) -> None:
        track = message.track
        self.push_screen(
            ConfirmScreen(f"Remove “{track.title}” from this playlist?"),
            lambda confirmed: self._remove_track(
                message.playlist_id, track.video_id, track.title, confirmed
            ),
        )

    def _remove_track(
        self, playlist_id: str, video_id: str, title: str, confirmed: bool | None
    ) -> None:
        if not confirmed:
            return
        self.playlist_mutation_worker(
            lambda: self._do_remove(playlist_id, video_id, title)
        )

    def _do_remove(self, playlist_id: str, video_id: str, title: str) -> str:
        self.client.library.remove_track(playlist_id, video_id)
        # If the daemon is playing this playlist, drop the track from its
        # queue and loop snapshot too (runs on the worker thread).
        ipc.sync_playlist_removal(playlist_id, video_id)
        return f"Removed “{title}” from playlist"

    @on(LibraryTree.CreatePlaylistRequested)
    def _on_create_playlist_requested(
        self, message: LibraryTree.CreatePlaylistRequested
    ) -> None:
        self.push_screen(PlaylistNameScreen("Create playlist"), self._create_playlist)

    def _create_playlist(self, name: str | None) -> None:
        if not name:
            return
        self.playlist_mutation_worker(lambda: self._do_create(name))

    def _do_create(self, name: str) -> str:
        self.client.library.create_playlist(name)
        return f"Created playlist “{name}”"

    @on(LibraryTree.RenamePlaylistRequested)
    def _on_rename_playlist_requested(
        self, message: LibraryTree.RenamePlaylistRequested
    ) -> None:
        self.push_screen(
            PlaylistNameScreen("Rename playlist", initial=message.title),
            lambda name: self._rename_playlist(
                message.playlist_id, message.title, name
            ),
        )

    def _rename_playlist(
        self, playlist_id: str, old_title: str, name: str | None
    ) -> None:
        if not name or name == old_title:
            return
        self.playlist_mutation_worker(lambda: self._do_rename(playlist_id, name))

    def _do_rename(self, playlist_id: str, name: str) -> str:
        self.client.library.rename_playlist(playlist_id, name)
        return f"Renamed playlist to “{name}”"

    @work(thread=True, exit_on_error=False)
    def playlist_mutation_worker(self, mutate: Callable[[], str]) -> str:
        """Run one playlist mutation off the UI thread and return a status line."""
        return mutate()

    def _on_playlist_mutation_finished(self, worker: Worker[str]) -> None:
        if worker.state is WorkerState.SUCCESS:
            self._refresh_library()
            status = worker.result or "Done"
            self.set_status(status)
            self.notify(status, title="Playlists")
        else:
            self.notify(
                f"Playlist update failed: {worker.error}",
                title="Playlists",
                severity="error",
            )

    def _refresh_library(self) -> None:
        """Reload library playlists after a mutation.

        ponytail: full tree rebuild collapses open playlists; patch the
        affected node in place if that ever annoys anyone.
        """
        if self._library_worker is not None and self._library_worker.is_running:
            self._library_worker.cancel()
        self._library_worker = self.library_worker()

    def action_next_track(self) -> None:
        """Advance to the next track; drop a second press while one is in flight.

        The daemon also advances on track-end, so a queued double skip would
        otherwise fire twice; the guard collapses a double press into one.
        A pending play is abandoned: ``next`` replaces what it was fetching.
        """
        if self._next_pending:
            return
        if self._play_worker is not None:
            # Abandon the in-flight play in the UI; the daemon cancels it when
            # the next request arrives, and its late response is ignored.
            self._play_worker = None
            self._pending_play = None
        self._next_pending = True
        self.set_status("Resolving stream…")
        self._next_worker = self.next_rpc_worker(
            {"cmd": "next"}, timeout=_PLAY_RPC_TIMEOUT
        )

    def action_toggle_auto_next(self) -> None:
        """Toggle the one Auto control (``a``), whichever mode is active.

        Auto-next-v2 replaces classic auto-next and the two modes are never
        both in play, so there is a single Auto button/key. The button's
        mode is sticky for the session (see ``_auto_v2_mode``): once v2 has
        been enabled — from the CLI (``music-cli auto-next-v2 enable``) —
        ``a`` toggles v2 on/off and the button stays "Auto-next v2" even
        while off. A downloaded v2 model also claims the control on a cold
        start (v2 enabled in an earlier session, then turned off), so
        there is always a TUI way back to v2; only before v2 has ever been
        set up does ``a`` toggle the classic switch.
        """
        from music_cli.auto_next_v2.model import model_is_downloaded

        model_downloaded = model_is_downloaded()
        if self._auto_v2_mode or model_downloaded:
            if (
                self._auto_v2_mode
                and not self._auto_next_v2
                and not self._auto_next_v2_ready
                and not model_downloaded
            ):
                self.set_status(
                    "Auto-next v2 model not downloaded — run `music-cli auto-next-v2 enable`"
                )
                return
            self._auto_v2_mode = True
            self._settings_store.set(SETTING_AUTO_NEXT_V2, not self._auto_next_v2)
            self.state_worker({"cmd": "auto_next_v2_reload"})
        else:
            self.state_worker({"cmd": "auto_next", "state": "toggle"})

    def action_like_track(self) -> None:
        self.state_worker({"cmd": "feedback", "kind": "like"})

    def action_dislike_track(self) -> None:
        self.state_worker({"cmd": "feedback", "kind": "dislike"})

    def action_recommend_good(self) -> None:
        """Mark the current auto-next-v2 pick as a good recommendation."""
        self.state_worker({"cmd": "feedback", "kind": "rec_good"})

    def action_recommend_bad(self) -> None:
        """Mark the current auto-next-v2 pick as a bad recommendation."""
        self.state_worker({"cmd": "feedback", "kind": "rec_bad"})

    def action_toggle_loop(self) -> None:
        self.state_worker({"cmd": "loop", "state": "toggle"})

    def action_toggle_playback(self) -> None:
        # While a track is resolving, the daemon still has the previous track
        # loaded; a toggle would play/pause that stale track, then the resolved
        # one would start on top. Drop the press until the play lands.
        if self._pending_play or self._next_pending:
            return
        self.rpc_worker({"cmd": "toggle"})

    def action_download_track(self) -> None:
        """Download the track currently selected in the focused pane."""
        track = self._selected_track()
        if track is None:
            self.notify(
                "Select a track to download", title="Download", severity="warning"
            )
            return
        video_id, title = track[0], track[1]
        self.set_status(f"Downloading “{title}”…")
        self.download_worker({"cmd": "download", "video_id": video_id})

    def _selected_track(self) -> tuple[str, str, str] | None:
        """(video_id, title, subtitle) for the selected row in the focused pane."""
        focused = self.focused
        if focused is None:
            return None
        if isinstance(focused, LibraryTree):
            return focused.selected_track()
        if isinstance(focused, (QueueList, HistoryList)):
            track = focused.track_at(getattr(focused, "index", None))
            if track is None:
                return None
            return track.video_id, track.title, " • ".join(track.artists)
        if isinstance(focused, ResultsTable):
            result = focused.selected_result()
            if result is not None and result.video_id:
                return result.video_id, result.title, result.subtitle
        return None

    def action_seek_forward(self) -> None:
        self._seek(5)

    def action_seek_back(self) -> None:
        self._seek(-5)

    def _seek(self, delta: int) -> None:
        self.rpc_worker({"cmd": "seek", "offset": delta})

    def action_volume_up(self) -> None:
        self._change_volume(5)

    def action_volume_down(self) -> None:
        self._change_volume(-5)

    def _change_volume(self, delta: int) -> None:
        self.state_worker({"cmd": "volume", "delta": delta})

    def action_toggle_mute(self) -> None:
        self.state_worker({"cmd": "mute", "state": "toggle"})

    def action_focus_search(self) -> None:
        self.query_one("#search-input", Input).focus()

    def action_focus_results(self) -> None:
        self.query_one(ResultsTable).focus()

    def action_pane_left(self) -> None:
        self._move_pane("left")

    def action_pane_right(self) -> None:
        self._move_pane("right")

    def action_pane_up(self) -> None:
        self._move_pane("up")

    def action_pane_down(self) -> None:
        self._move_pane("down")

    # Opposite direction lookup for history tracking.
    _OPPOSITE: ClassVar[dict[str, str]] = {
        "left": "right",
        "right": "left",
        "up": "down",
        "down": "up",
    }

    def _resolve_history_target(self, widget_id: str, direction: str) -> str | None:
        """Resolve a target id from focus history, or None if stale."""
        entry = self._focus_history.get(widget_id, {}).get(direction)
        if entry is None:
            return None
        # Verify the target widget still exists and is visible.
        try:
            w = self.query_one(f"#{entry}")
        except Exception:  # noqa: BLE001 — widget removed from DOM
            self._prune_history(widget_id)
            return None
        if not w.display:
            return None
        return entry

    def _prune_history(self, widget_id: str) -> None:
        """Remove all history entries for a widget (e.g. it left the DOM)."""
        self._focus_history.pop(widget_id, None)
        # Also purge any edges pointing to this widget.
        for edges in list(self._focus_history.values()):
            for direction, target_id in list(edges.items()):
                if target_id == widget_id:
                    del edges[direction]

    def _move_pane(self, direction: str) -> None:
        focused = self.focused
        if focused is None or focused.id is None:
            return
        source_id = focused.id

        # 1. History takes priority: return along the path we came from.
        target = self._resolve_history_target(source_id, direction)

        # 2. Fall back to the static PANE_NAV on first traversal.
        if target is None:
            target = self.PANE_NAV.get(source_id, {}).get(direction)

        if target is None:
            return

        widget = self.query_one(f"#{target}")
        if not widget.display:
            return

        # 3. Record the reverse edge so the target knows how to return.
        rev = self._OPPOSITE.get(direction)
        if rev is not None:
            if target not in self._focus_history:
                self._focus_history[target] = {}
            self._focus_history[target][rev] = source_id

        # 4. Also update the forward edge on the source so the same direction
        #    later goes to the same place (not clobbered by a stale default).
        if source_id not in self._focus_history:
            self._focus_history[source_id] = {}
        self._focus_history[source_id][direction] = target

        # Focus the target widget directly if it's focusable; otherwise sink
        # to its first focusable child (e.g. #playlist-pane → LibraryTree).
        if widget.focusable:
            child = widget
            widget.focus()
        else:
            child = next(
                (c for c in widget.walk_children(Widget) if c.focusable),
                widget,
            )
            child.focus()

        if direction == "up" and isinstance(child, ResultsTable) and child.row_count:
            child.move_cursor(row=child.row_count - 1)

    def set_status(self, text: str) -> None:
        self.query_one(NowPlaying).set_status(text)


def _fmt_bytes(n: int) -> str:
    """Pretty-print a byte count ("900 B", "3.4 MB")."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if unit == "B":
            return f"{int(size)} B" if size >= 1 else ""
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"
