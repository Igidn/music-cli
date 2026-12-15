"""Now-playing bar: track metadata, progress and volume."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.color import Gradient
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import ProgressBar, Static

from ...yt.search import format_duration
from .waveform import Waveform, _gradient_colors


def _bar_gradient(theme) -> Gradient:
    colors = _gradient_colors(theme)
    return Gradient(
        (0.0, colors[0]),
        (0.6, colors[1]),
        (1.0, colors[3]),
    )


class NowPlaying(Widget):
    """Bottom bar showing the current track, playback progress and volume."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._has_track = False
        self._paused = False
        self._duration: float = 0.0
        self._position: float = 0.0
        self._waveform_started = False
        self._lyrics: list[tuple[float, str]] = []
        self._lyric_index = 0
        self._track_key: tuple[str, str] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="np-head"):
            yield Static("♪", id="np-icon")
            with Vertical(id="np-meta"):
                yield Static("Nothing playing", id="np-title")
                yield Static(
                    "Type to search, or press / to focus the search box",
                    id="np-subtitle",
                )
            yield Static("♪ ♪ ♪", id="np-lyric")
            yield Static("", id="np-rating", classes="hidden")
            yield Static("Loop", id="np-loop", classes="off")
            yield Static("Auto", id="np-auto", classes="off")
            yield Static("", id="np-score", classes="hidden")
            yield Static("", id="np-volume")
            yield Static("--:-- / --:--", id="np-time")
        yield Waveform(id="np-waveform")
        yield ProgressBar(
            total=0,
            show_eta=False,
            show_percentage=False,
            id="np-progress",
        )
        with Horizontal(id="np-foot"):
            yield Static("Ready", id="np-status")

    def _apply_theme(self) -> None:
        bar = self.query_one("#np-progress", ProgressBar)
        bar.gradient = _bar_gradient(self.app.current_theme)
        self.query_one(Waveform)._apply_theme()

    def on_mount(self) -> None:
        self._apply_theme()

    def set_track(
        self, title: str, subtitle: str, duration: float | None = None
    ) -> None:
        self.query_one("#np-title", Static).update(title)
        self.query_one("#np-subtitle", Static).update(subtitle)
        self._has_track = True
        if duration:
            self._duration = float(duration)
        # Status pushes re-call set_track for the same track on every
        # heartbeat; only reset the per-track state when it actually changes,
        # otherwise lyrics fetched after the first push get wiped again.
        if (title, subtitle) != self._track_key:
            self._track_key = (title, subtitle)
            self._waveform_started = False
            self.set_rating(None)
            self.set_score(None)
            self._lyrics = []
            self._lyric_index = 0
            self.query_one("#np-lyric", Static).update("♪ ♪ ♪")
            waveform = self.query_one(Waveform)
            waveform.set_seed(f"{title} — {subtitle}")
            waveform.set_active(False)
            waveform.set_paused(self._paused)
        self._render_icon()
        self._render_time()

    def clear_track(self) -> None:
        self._has_track = False
        self._paused = False
        self._duration = 0.0
        self._position = 0.0
        self._waveform_started = False
        self._track_key = None
        self._lyrics = []
        self._lyric_index = 0
        self.query_one("#np-title", Static).update("Nothing playing")
        self.query_one("#np-subtitle", Static).update(
            "Type to search, or press / to focus the search box"
        )
        self.query_one("#np-progress", ProgressBar).update(progress=0, total=0)
        self.query_one("#np-time", Static).update("--:-- / --:--")
        self.query_one("#np-lyric", Static).update("♪ ♪ ♪")
        self.set_rating(None)
        self.set_score(None)
        self.query_one(Waveform).set_active(False)
        self._render_icon()

    def set_paused(self, paused: bool) -> None:
        if paused != self._paused:
            self._paused = paused
            self._render_icon()
        self.query_one(Waveform).set_paused(paused)

    def set_progress(self, position: float, duration: float) -> None:
        # Keep the waveform flat (idle) until playback actually moves: while
        # a track loads or is otherwise silent, position sits at 0, so the
        # bars stay down instead of dancing to nothing.
        if position > 0 and not self._waveform_started:
            self._waveform_started = True
            self.query_one(Waveform).set_active(True)
        self._position = max(0.0, position)
        if duration:
            self._duration = duration
        if self._has_track:
            self.query_one("#np-progress", ProgressBar).update(
                progress=self._position,
                total=self._duration,
            )
            self._render_time()
            self._render_lyric()

    def set_lyrics(self, lyrics: list[tuple[float, str]]) -> None:
        self._lyrics = lyrics
        self._lyric_index = 0
        self._render_lyric()

    def set_status(self, text: str) -> None:
        self.query_one("#np-status", Static).update(text)

    def set_volume(self, volume: int, muted: bool) -> None:
        text = f"Vol {volume}%"
        if muted:
            text += " · muted"
        self.query_one("#np-volume", Static).update(text)

    def set_modes(
        self,
        auto_next: bool,
        loop: bool,
        auto_next_v2: bool = False,
        auto_v2_mode: bool = False,
    ) -> None:
        self.query_one("#np-loop", Static).set_classes(("on",) if loop else ("off",))
        # One Auto button for both modes: auto-next-v2 replaces classic
        # auto-next. While v2 mode is active (sticky for the TUI session
        # once v2 has been enabled) the badge reads "Auto-next v2" and
        # reflects the v2 switch — including greyed off when v2 is toggled
        # off, never reverting to the classic "Auto" badge. Otherwise it
        # is the classic Auto badge reflecting the classic switch.
        auto = self.query_one("#np-auto", Static)
        if auto_v2_mode:
            auto.update("Auto-next v2")
            auto.set_classes(("on",) if auto_next_v2 else ("off",))
        else:
            auto.update("Auto")
            auto.set_classes(("on",) if auto_next else ("off",))

    def set_rating(self, rating: str | None) -> None:
        """Show ♥ Liked / ✕ Disliked for the current track; hidden if unrated."""
        widget = self.query_one("#np-rating", Static)
        if rating == "like":
            widget.update("♥ Liked")
            widget.set_classes(("liked",))
        elif rating == "dislike":
            widget.update("✕ Disliked")
            widget.set_classes(("disliked",))
        else:
            widget.update("")
            widget.set_classes(("hidden",))

    def set_score(self, score: float | None) -> None:
        """Show the auto-next-v2 preference score, e.g. ``0.83``.

        Permanent debug HUD: hidden only when there is no score (v2 off,
        unembedded track, or no feedback yet). The bare number keeps it
        from doubling the "v2" already shown by the Auto-next v2 badge.
        """
        widget = self.query_one("#np-score", Static)
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            widget.update(f"{score:.2f}")
            widget.set_classes(("on",))
        else:
            widget.update("")
            widget.set_classes(("hidden",))

    def _render_icon(self) -> None:
        icon = self.query_one("#np-icon", Static)
        if not self._has_track:
            icon.update("♪")
            self.set_classes(())
        elif self._paused:
            icon.update("⏸")
            self.set_classes(("has-track", "paused"))
        else:
            icon.update("▶")
            self.set_classes(("has-track",))

    def _render_time(self) -> None:
        if not self._has_track:
            return
        pos = format_duration(self._position) or "--:--"
        dur = format_duration(self._duration) or "--:--"
        self.query_one("#np-time", Static).update(f"{pos} / {dur}")

    def _render_lyric(self) -> None:
        lyric = self.query_one("#np-lyric", Static)
        if not self._lyrics:
            lyric.update("♪ ♪ ♪")
            return
        while (
            self._lyric_index < len(self._lyrics)
            and self._position >= self._lyrics[self._lyric_index][0]
        ):
            self._lyric_index += 1
        if self._lyric_index:
            lyric.update(self._lyrics[self._lyric_index - 1][1])
        else:
            lyric.update("♪ ♪ ♪")
