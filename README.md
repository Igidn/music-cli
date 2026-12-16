<h2 align="center">music-cli</h2>

<p align="center">An ad-free YouTube Music player for your terminal.</p>

> **Note:** music-cli currently supports **macOS** and **Linux** only.

![screenshot](screenshot/pic1.png)

music-cli got both TUI and CLI; both of them are in sync, allowing agent controls (you can play music though CLI without the TUI and keeping it run in the background).

## Installation

```sh
curl -fsSL https://raw.githubusercontent.com/Igidn/music-cli/main/install.sh | sh
```

Requires **Python 3.10+** To install manually:

```sh
git clone https://github.com/Igidn/music-cli.git ~/music-cli &&
cd ~/music-cli &&
uv tool install .
```

On **Linux**, you also need GStreamer MP4/AAC plugins:

```sh
# Debian / Ubuntu
sudo apt install gst-plugins-good1.0 gst-libav1.0

# Fedora / RHEL
sudo dnf install gstreamer1-plugins-good gstreamer1-libav

# Arch
sudo pacman -S gst-plugins-good gst-libav
```

Login to YouTube Music:

```sh
music-cli login
```

## Commands

| Command | Description |
| --- | --- |
| `play <query>` | Play a search result |
| `play --video-id <id>` | Play a specific video |
| `play --playlist <id>` | Play a playlist |
| `download <id>` | Download a track for offline listening |
| `pause` / `resume` / `toggle` | Transport control |
| `next` / `stop` | Skip ahead / halt playback |
| `seek +30` / `seek 120` | Skip forward or jump to a position |
| `volume 50` / `volume +10` | Set or adjust the volume |
| `mute on` / `loop on` / `auto-next on` | Toggle settings |
| `status` / `queue` | Current track and up-next list |
| `queue add <query>` / `queue add --video-id <id>` | Queue a track to play next |
| `queue clear` | Clear the up-next queue and turn auto-next off (including auto-next-v2) |
| `search "..."` | Search YouTube Music |
| `playlists list` / `playlists play <id>` | List and play playlists |
| `playlists downloaded` | List offline downloads |
| `history` | Recently played tracks |
| `lyrics [query]` | Print a track's lyrics (current track, or top search result) |
| `rpc setup <application id>` | Set the Discord application id for Rich Presence |
| `rpc toggle` | Turn Discord Rich Presence on or off |
| `auto-next-v2 enable` | Download the embedding model and turn auto-next-v2 on |
| `auto-next-v2 disable` / `auto-next-v2 disable --purge` | Turn auto-next-v2 off; `--purge` also deletes model, embeddings and feedback |
| `auto-next-v2 status` | Show auto-next-v2 state, indexed tracks, likes/dislikes |
| `like` / `dislike` | Rate the current track (or `--video-id <id>`) |
| `rec-good` / `rec-bad` | Mark the current auto-next-v2 pick as a good/bad recommendation (trains the ranker without rating the track) |

## Keybindings

| Key | Action |
| --- | --- |
| `/` | Search |
| `Space` | Play / Pause |
| `Alt+←` / `Alt+→` | Seek ±5s |
| `n` | Next track |
| `Ctrl+n` | Queue selected track next |
| `a` / `l` / `m` | Auto-next (toggles auto-next-v2 while it's enabled) / Loop / Mute |
| `+` / `-` | Volume |
| `Ctrl+d` | Download current track |
| `L` / `D` | Like / dislike current track |
| `G` / `B` | Mark the current auto-next-v2 pick as a good / bad recommendation |
| `q` | Quit, music keeps playing in the background |
| `Ctrl+q` | Quit and stop playback |

## Auto-next v2 (optional)

Auto-next v2 reranks the current YouTube queue (plus tracks you liked) by
comparing audio embeddings (LAION-CLAP), steered by your likes, dislikes,
skips and completions. Ranking is restricted to the current track's
embedding-space genre neighbourhood — including liked-track injection — and
early skips decay with a 7-day half-life. Tracks that score clearly below
what you already liked (more than `LIKED_FLOOR_MARGIN` under the least
similar liked track, once at least two liked tracks are embedded) are
removed outright rather than played as filler. Until queue tracks are embedded it
simply plays in YouTube order. Explicit likes/dislikes/clears are recorded
even while v2 is off; implicit skips/completions are not logged while it is
off. It is **off by default and costs nothing until enabled**:

```sh
uv tool install 'music-cli[auto-next-v2]'   # optional ML dependencies (several GB)
music-cli auto-next-v2 enable               # warns + confirms, downloads the model (~600 MB)
music-cli auto-next-v2 status
music-cli auto-next-v2 disable              # stop immediately; keeps model/data
music-cli auto-next-v2 disable --purge      # also deletes model, embeddings, feedback
```

Enable-time compute warning: besides the one-time ~600 MB model download from
Hugging Face (and the multi-GB `[auto-next-v2]` dependencies), while enabled
auto-next v2 also downloads upcoming YouTube queue tracks into the local
audio cache and embeds them in the background — network, disk, CPU (or GPU)
time, RAM held by the loaded model, heat and battery, for cached-track
indexing and every newly played track. Embeddings and feedback stay local
on your machine.

## License

MIT. See [LICENSE](LICENSE).
