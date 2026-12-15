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
MODEL_DIR_NAME = "laion-clap-htsat-fused"
EMBEDDING_DIM = 512
SAMPLE_RATE = 48000
WINDOW_SECONDS = 10.0
CHUNK_FRACTIONS = (0.25, 0.5, 0.75)
#: Loaded weights are released after this much idle time (checked lazily on
#: the daemon's status heartbeat; the next embedding simply reloads them).
MODEL_IDLE_UNLOAD_SECONDS = 300.0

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


def model_is_downloaded(directory: str | Path | None = None) -> bool:
    """Whether a completed model download is present at ``directory``."""
    target = Path(directory) if directory is not None else model_dir()
    return (target / "config.json").is_file()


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

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=str(target),
    )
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

    model_id = MODEL_ID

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
        self._ensure_loaded()
        import torch

        with self._inference_lock:
            inputs = self._processor(
                audio=[list(chunk) for chunk in chunks],
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            inputs = {
                key: value.to(self._device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with torch.no_grad():
                features = self._model.get_audio_features(**inputs)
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
            with self._lock, self._inference_lock:
                self._drop_weights()
            return True
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if not self._inference_lock.acquire(blocking=False):
                return False
            try:
                self._drop_weights()
            finally:
                self._inference_lock.release()
        finally:
            self._lock.release()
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
        self.unload()
        return True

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
