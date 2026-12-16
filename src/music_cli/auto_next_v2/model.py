"""The pinned embedding model: LAION-CLAP (fused), loaded lazily.

Everything torch/transformers-related lives in this module and is imported
only inside methods, so the default install, CI, and ordinary startup never
touch the ML stack. Audio decoding goes through an ``ffmpeg`` subprocess
(yt-dlp already depends on ffmpeg being present): torchaudio's AAC support
varies by platform, ffmpeg's does not. If decoding or inference fails for a
file, the caller simply leaves that track unindexed — embedding must never
block or break playback.
"""

from __future__ import annotations

import array
import importlib.util
import shutil
import subprocess
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..storage.cache import default_cache_dir
from .rank import normalize

MODEL_ID = "laion/clap-htsat-fused"
#: Pinned checkpoint revision (HF commit sha) — downloads are reproducible.
MODEL_REVISION = "365dea6ef167def6676140ed93bbc43f84dabb28"
#: Stored embeddings are keyed by this, not the bare repo id, so changing
#: the pinned checkpoint can never silently reuse incompatible embeddings.
MODEL_KEY = f"{MODEL_ID}@{MODEL_REVISION}"
#: Written into a download only after it completes; its presence marks a
#: fully staged snapshot (see :func:`ensure_model_downloaded`).
MODEL_COMPLETE_MARKER = ".music-cli-download-complete"
MODEL_DIR_NAME = "laion-clap-htsat-fused"
EMBEDDING_DIM = 512
SAMPLE_RATE = 48000
WINDOW_SECONDS = 10.0
CHUNK_FRACTIONS = (0.25, 0.5, 0.75)
#: Loaded weights are released after this much idle time (checked lazily on
#: the daemon's status heartbeat; the next embedding simply reloads them).
#: Kept short: the ~600 MB of weights are not worth holding in RAM when a
#: reload only costs seconds, so anything idle is evicted quickly.
MODEL_IDLE_UNLOAD_SECONDS = 20.0

# numpy is deliberately absent: nothing imports it directly, and
# torch/transformers pull it in transitively.
AUTO_NEXT_V2_DEPENDENCIES = ("torch", "transformers", "huggingface_hub")


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns an audio file into one embedding vector."""

    model_id: str

    def embed_file(self, path: str | Path) -> list[float]:
        """Return the (mean-pooled, L2-normalised) embedding for ``path``."""
        ...


def model_dir() -> Path:
    """Where the model weights live, next to the audio cache."""
    return default_cache_dir() / "models" / MODEL_DIR_NAME


def _has_model_weights(target: Path) -> bool:
    """Whether a top-level weights file is present in ``target``."""
    if not target.is_dir():
        return False
    return any(
        path.is_file()
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for path in target.glob(pattern)
    )


def model_is_downloaded(directory: str | Path | None = None) -> bool:
    """Whether a completed model download is present at ``directory``.

    A lone ``config.json`` (an interrupted download) does not count: the
    directory must carry the completion marker written by
    :func:`ensure_model_downloaded`, or both a config and actual weights.
    """
    target = Path(directory) if directory is not None else model_dir()
    if (target / MODEL_COMPLETE_MARKER).is_file():
        return True
    return (target / "config.json").is_file() and _has_model_weights(target)


def missing_auto_next_v2_dependencies() -> list[str]:
    """Optional ``[auto-next-v2]`` extras not installed in this environment."""
    missing = []
    for name in AUTO_NEXT_V2_DEPENDENCIES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    return missing


def ensure_model_downloaded(
    directory: str | Path | None = None,
) -> Path:
    """Download the pinned checkpoint into ``directory`` (no-op if present).

    The CLI calls this during ``auto-next-v2 enable``; the daemon never downloads
    on a request path. Raises whatever the download raises — a failed or
    interrupted download leaves the setting off (the caller flips it only
    after success).
    """
    target = Path(directory) if directory is not None else model_dir()
    if model_is_downloaded(target):
        return target
    from huggingface_hub import snapshot_download

    # Download into a sibling staging dir first and swap it into place
    # only once complete: an interrupted download can never leave a
    # half-written checkpoint at ``target`` masquerading as present (the
    # old code downloaded straight into ``target``, where a stray
    # config.json alone made model_is_downloaded() return True).
    staging = target.parent / f".{target.name}.partial"
    target.parent.mkdir(parents=True, exist_ok=True)
    if staging.is_dir() and not staging.is_symlink():
        shutil.rmtree(staging)
    elif staging.exists() or staging.is_symlink():
        staging.unlink()
    staging.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=MODEL_ID,
            revision=MODEL_REVISION,
            local_dir=str(staging),
        )
        (staging / MODEL_COMPLETE_MARKER).write_text("", encoding="utf-8")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if staging.is_symlink() or staging.is_file():
            staging.unlink(missing_ok=True)
        raise
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)
    elif target.exists() or target.is_symlink():
        target.unlink()
    staging.rename(target)
    return target


def chunk_starts(duration_seconds: float) -> list[float]:
    """Start offsets (seconds) of the windows embedded for one track.

    One 10 s window centred on each of the 25% / 50% / 75% points, clamped
    to the file; a track no longer than one window embeds as a single chunk.
    """
    if duration_seconds <= WINDOW_SECONDS:
        return [0.0]
    latest = duration_seconds - WINDOW_SECONDS
    starts = []
    for fraction in CHUNK_FRACTIONS:
        center = fraction * duration_seconds
        starts.append(max(0.0, min(latest, center - WINDOW_SECONDS / 2)))
    return starts


def select_chunks(
    samples: Sequence[float],
    *,
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = WINDOW_SECONDS,
) -> list[tuple[float, ...]]:
    """Slice decoded mono samples into the windows :func:`chunk_starts` picks."""
    if not samples:
        return []
    duration = len(samples) / sample_rate
    if duration <= window_seconds:
        return [tuple(samples)]
    width = int(window_seconds * sample_rate)
    chunks = []
    for start in chunk_starts(duration):
        offset = int(start * sample_rate)
        chunk = tuple(samples[offset : offset + width])
        if chunk:
            chunks.append(chunk)
    return chunks


_ACTIVE_DECODE_PROCESSES: set[subprocess.Popen[bytes]] = set()
_ACTIVE_DECODE_LOCK = threading.Lock()


def _register_decode(proc: subprocess.Popen[bytes]) -> None:
    with _ACTIVE_DECODE_LOCK:
        _ACTIVE_DECODE_PROCESSES.add(proc)


def _unregister_decode(proc: subprocess.Popen[bytes]) -> None:
    with _ACTIVE_DECODE_LOCK:
        _ACTIVE_DECODE_PROCESSES.discard(proc)


def terminate_active_decodes() -> int:
    """Terminate any in-flight ffmpeg decodes (quit/disable must be instant).

    Without this, exiting the daemon would orphan the decode subprocess,
    which then keeps running (and holding its pipe) after the parent is
    gone. Returns how many processes were signalled.
    """
    with _ACTIVE_DECODE_LOCK:
        procs = list(_ACTIVE_DECODE_PROCESSES)
    for proc in procs:
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001, S110 — already exited is fine
            pass
    return len(procs)


def decode_audio(path: str | Path) -> array.array[float]:
    """Decode ``path`` to mono float32 samples at 48 kHz via ffmpeg.

    Returns the ``array('f')`` directly: converting a whole track to a tuple
    of Python floats would multiply its memory several-fold, and callers only
    need a Sequence plus ≤10 s slices of it.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not available to decode audio for embedding")
    proc = subprocess.Popen(  # noqa: S603 — fixed argv, path is a cache file
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    _register_decode(proc)
    try:
        stdout, stderr = proc.communicate()
    finally:
        _unregister_decode(proc)
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg could not decode {path}: {detail}")
    samples = array.array("f")
    # 4-byte alignment guard: drop a trailing partial float32 frame.
    samples.frombytes(stdout[: len(stdout) - len(stdout) % 4])
    return samples


class ClapEmbedder:
    """LAION-CLAP over 3 windows per track. Loads the model on first use."""

    model_id = MODEL_KEY

    def __init__(self, directory: str | Path | None = None) -> None:
        self._directory = Path(directory) if directory is not None else model_dir()
        self._model = None
        self._processor = None
        self._device = None
        self._last_used_at: float | None = None
        self._lock = threading.Lock()
        # Serialises processor+forward: lazy-embed and warming threads must
        # never run CLAP inference concurrently on the shared model.
        self._inference_lock = threading.Lock()

    def embed_file(self, path: str | Path) -> list[float]:
        samples = decode_audio(path)
        chunks = select_chunks(samples)
        if not chunks:
            raise RuntimeError(f"no audio decoded from {path}")
        import torch

        # Hold the inference lock from load through the forward pass (lock
        # order inference -> _lock, matching unload) and capture local
        # references: unload can then never drop the weights between
        # _ensure_loaded() and inference (the old race). Mean-pooling
        # below is pure arithmetic on the detached vectors, so it stays
        # outside the lock.
        with self._inference_lock:
            self._ensure_loaded()
            processor = self._processor
            model = self._model
            device = self._device
            inputs = processor(
                audio=[list(chunk) for chunk in chunks],
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            inputs = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with torch.no_grad():
                features = model.get_audio_features(**inputs)
            # transformers 5.x returns a BaseModelOutputWithPooling whose
            # pooler_output is the projected embedding; 4.x returns it directly.
            pooled_output = getattr(features, "pooler_output", None)
            tensor = pooled_output if pooled_output is not None else features
            vectors = tensor.detach().cpu().float().tolist()
            self._last_used_at = time.monotonic()
        dim = len(vectors[0]) if vectors else 0
        pooled = [sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim)]
        return list(normalize(tuple(pooled)))

    def unload(self, *, wait: bool = True) -> bool:
        """Drop the loaded weights so RAM is released. Returns True if dropped.

        ``wait=False`` (quit/disable) never blocks on an in-flight
        embedding: active ffmpeg decodes are terminated immediately, and
        if inference currently holds the lock the weights are simply left
        for the idle eviction / process exit to reclaim — the caller must
        not be stalled behind a forward pass that may take seconds.
        """
        terminate_active_decodes()
        if wait:
            # Inference lock first (the embed path's order) so a forward
            # pass in flight finishes before its weights disappear.
            with self._inference_lock, self._lock:
                self._drop_weights()
            return True
        if not self._inference_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                self._drop_weights()
        finally:
            self._inference_lock.release()
        return True

    def _drop_weights(self) -> None:
        self._model = None
        self._processor = None
        self._device = None
        self._last_used_at = None

    def unload_if_idle(self, idle_seconds: float = MODEL_IDLE_UNLOAD_SECONDS) -> bool:
        """Release the weights after ``idle_seconds`` without an embedding.

        Returns True when this call actually unloaded. The next embedding
        reloads on demand, so eviction costs one model load (~seconds) on
        the next background embed — never blocking playback.
        """
        if self._model is None or self._last_used_at is None:
            return False
        if time.monotonic() - self._last_used_at < idle_seconds:
            return False
        # Non-blocking: never stall the status heartbeat behind a forward
        # pass (or a model load) — busy inference simply defers eviction.
        return self.unload(wait=False)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import ClapModel, ClapProcessor

            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) is not None and (
                torch.backends.mps.is_available()
            ):
                device = "mps"
            else:
                device = "cpu"
            self._processor = ClapProcessor.from_pretrained(
                str(self._directory), revision=MODEL_REVISION
            )
            self._model = (
                ClapModel.from_pretrained(str(self._directory), revision=MODEL_REVISION)
                .to(device)
                .eval()
            )
            self._device = device
            self._last_used_at = time.monotonic()
