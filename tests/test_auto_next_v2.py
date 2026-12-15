"""Auto-next v2: ranker maths, store, schema migration, model plumbing.

Everything hermetic: synthetic vectors, tmp-path databases, a fake
``huggingface_hub`` module, and a fake embedder. No network, no torch.
"""

from __future__ import annotations

import array
import shutil
import sqlite3
import sys
import time
import types
import wave
from typing import ClassVar

import pytest

from music_cli.auto_next_v2 import model as auto_next_v2_model
from music_cli.auto_next_v2.engine import AutoNextV2Engine, backfill_embeddings
from music_cli.auto_next_v2.rank import (
    FeedbackEvent,
    cosine,
    diversify_scored,
    latest_ratings,
    normalize,
    pick_auto_next_v2,
    preference_vector,
    rank_candidates,
    ranked_auto_next_v2_picks,
)
from music_cli.auto_next_v2.store import AutoNextV2Store
from music_cli.core.db import SCHEMA_VERSION, ensure_schema, open_db

NOW = 1_700_000_000.0


def event(video_id, kind, at=NOW):
    return FeedbackEvent(video_id=video_id, kind=kind, created_at=at)


class TestVectorMath:
    def test_cosine(self):
        assert cosine((1, 0), (1, 0)) == pytest.approx(1)
        assert cosine((1, 0), (0, 1)) == pytest.approx(0)
        assert cosine((1, 0), (-1, 0)) == pytest.approx(-1)
        assert cosine((0, 0), (1, 0)) == 0
        assert cosine((1, 0), (1, 0, 0)) == 0

    def test_normalize(self):
        assert normalize((3, 4)) == pytest.approx((0.6, 0.8))
        assert normalize((0, 0)) == (0, 0)

    def test_latest_ratings_supersede_and_clear(self):
        events = [
            event("a", "like"),
            event("b", "dislike"),
            event("a", "dislike"),  # later rating wins
            event("b", "clear"),  # cleared entirely
            event("c", "like"),
            event("c", "skip"),  # implicit events are not ratings
        ]
        assert latest_ratings(events) == {"a": "dislike", "c": "like"}


class TestPreferenceVector:
    def test_like_pulls_query_toward_liked(self):
        embeddings = {"liked": (1.0, 0.0), "other": (0.0, 1.0)}
        query = preference_vector(embeddings, [event("liked", "like")], now=NOW)
        assert query == pytest.approx((1.0, 0.0))

    def test_dislike_does_not_move_query(self):
        # Positives-only preference vector: dislikes act at candidate
        # level, never by rotating the query (the negative-score bug).
        embeddings = {"hated": (1.0, 0.0), "liked": (0.0, 1.0)}
        events = [event("liked", "like"), event("hated", "dislike")]
        query = preference_vector(embeddings, events, now=NOW)
        assert query == pytest.approx((0.0, 1.0))
        assert (
            preference_vector(embeddings, [event("hated", "dislike")], now=NOW) is None
        )

    def test_liked_track_stays_positive_despite_many_similar_dislikes(self):
        # Regression: five near-identical dislikes must not flip the
        # preference vector away from the liked track they resemble.
        embeddings = {"liked": (1.0, 0.0)}
        events = [event("liked", "like")]
        for i in range(5):
            embeddings[f"hated{i}"] = (0.99, 0.141)
            events.append(event(f"hated{i}", "dislike"))
        query = preference_vector(embeddings, events, now=NOW)
        assert cosine(embeddings["liked"], query) > 0.9

    def test_no_feedback_falls_back_to_last_track(self):
        embeddings = {"cur": (0.0, 2.0)}
        query = preference_vector(embeddings, [], fallback_video_id="cur", now=NOW)
        assert query == pytest.approx((0.0, 1.0))

    def test_no_feedback_no_fallback_is_none(self):
        assert preference_vector({"cur": (1.0, 0.0)}, [], now=NOW) is None
        assert preference_vector({}, [], fallback_video_id="cur", now=NOW) is None

    def test_skip_does_not_move_query(self):
        # Skips are candidate-level penalties now; the vector itself is
        # positives-only regardless of skip age.
        anchored = {"skipped": (1.0, 0.0), "liked": (0.0, 1.0)}
        for at in (NOW, NOW - 70 * 24 * 3600):
            query = preference_vector(
                anchored,
                [event("liked", "like"), event("skipped", "skip", at=at)],
                now=NOW,
            )
            assert query == pytest.approx((0.0, 1.0))
        assert (
            preference_vector(anchored, [event("skipped", "skip", at=NOW)], now=NOW)
            is None
        )

    def test_complete_is_a_weak_positive(self):
        embeddings = {"done": (1.0, 0.0), "liked": (0.0, 1.0)}
        query = preference_vector(
            embeddings,
            [event("liked", "like"), event("done", "complete")],
            now=NOW,
        )
        assert 0 < query[0] < query[1]  # pulled toward done, less than liked

    def test_old_complete_weighs_less_than_fresh_complete(self):
        # 60 days = two 30-day half-lives: weight 0.5 -> 0.125, so the query
        # sits much closer to the liked anchor than with a fresh complete.
        embeddings = {"done": (1.0, 0.0), "liked": (0.0, 1.0)}
        fresh = preference_vector(
            embeddings,
            [event("liked", "like"), event("done", "complete", at=NOW)],
            now=NOW,
        )
        old = preference_vector(
            embeddings,
            [
                event("liked", "like"),
                event("done", "complete", at=NOW - 60 * 24 * 3600),
            ],
            now=NOW,
        )
        assert fresh[0] > old[0] > 0  # direction changes with decay applied


class TestRanking:
    EMBEDDINGS: ClassVar = {
        "cur": (1.0, 0.0),
        "similar": (0.9, 0.1),
        "different": (0.0, 1.0),
        "hated-twin": (0.95, 0.05),
    }

    def test_pick_prefers_similar_to_current(self):
        pick = pick_auto_next_v2(self.EMBEDDINGS, [], current_video_id="cur", now=NOW)
        assert pick == "hated-twin"  # closest to cur; no ratings yet

    def test_disliked_id_and_lookalikes_filtered(self):
        events = [event("hated-twin", "dislike"), event("cur", "like")]
        ranked = rank_candidates(
            self.EMBEDDINGS,
            (1.0, 0.0),
            current_video_id="cur",
            ratings=latest_ratings(events),
        )
        ids = [vid for vid, _ in ranked]
        assert "hated-twin" not in ids  # exact dislike
        assert "similar" not in ids  # cos > 0.9 to the dislike: hard filter
        assert ids == ["different"]

    def test_dislike_soft_penalty_demotes_similar_candidate(self):
        # Below the hard threshold a disliked neighbour still costs the
        # alpha penalty: "similar" beats "clean" on cos-to-query alone
        # (.95 > .85) but sits much closer to the dislike (.82 vs .09).
        embeddings = {
            "hated": (0.6, 0.8),
            "similar": (0.95, 0.3122),
            "clean": (0.85, -0.5268),
        }
        ranked = rank_candidates(embeddings, (1.0, 0.0), ratings={"hated": "dislike"})
        assert ranked[0][0] == "clean"
        assert ranked[1][0] == "similar"

    def test_liked_candidate_protected_from_negative_penalties(self):
        # Explicit-like protection: a liked candidate is exempt from both
        # the hard dislike filter (cos > 0.9 here) and the soft penalty.
        embeddings = {"fav": (0.9, 0.4359), "hated": (0.95, 0.05)}
        ranked = rank_candidates(
            embeddings,
            (1.0, 0.0),
            ratings={"fav": "like", "hated": "dislike"},
            negative_video_ids=["hated"],
        )
        scores = dict(ranked)
        assert scores["fav"] == pytest.approx(0.9, abs=1e-3)

    def test_recent_penalty_demotes_repeat(self):
        # a and b sit symmetrically around the query: equally similar to it,
        # but far from each other, so only the fatigue penalty separates them.
        embeddings = {"cur": (1.0, 0.0), "a": (0.9, 0.4359), "b": (0.9, -0.4359)}
        fresh = rank_candidates(embeddings, (1.0, 0.0), current_video_id="cur")
        tired = rank_candidates(
            embeddings,
            (1.0, 0.0),
            current_video_id="cur",
            recent_video_ids=["a"],
        )
        assert fresh[0][0] == "a"  # tie broken by id
        assert tired[0][0] == "b"

    def test_current_excluded_and_empty_pool(self):
        assert (
            pick_auto_next_v2({"cur": (1.0, 0.0)}, [], current_video_id="cur") is None
        )
        assert pick_auto_next_v2({}, [], current_video_id="cur") is None

    def test_diversity_reranks_near_duplicate_of_top_pick(self):
        # Raw scores vs the fallback query (cur): a .95, b .90, c .85.
        # b is a near-duplicate of a (cos ~0.99) while c sits opposite a's
        # orthogonal component (cos(c, a) ~0.64), so MMR demotes b below c:
        # b: .90 - .25*.99 ~ .65 < c: .85 - .25*.64 ~ .69.
        embeddings = {
            "cur": (1.0, 0.0, 0.0),
            "a": (0.95, 0.3122, 0.0),
            "b": (0.9, 0.4359, 0.0),
            "c": (0.85, -0.5268, 0.0),
        }
        ranked = ranked_auto_next_v2_picks(
            embeddings, [], current_video_id="cur", now=NOW
        )
        assert ranked == ["a", "c", "b"]
        # The diversifier itself, directly: same reorder from raw scores.
        scored = [("a", 0.95), ("b", 0.9), ("c", 0.85)]
        assert [vid for vid, _ in diversify_scored(embeddings, scored)] == [
            "a",
            "c",
            "b",
        ]


@pytest.fixture
def store(tmp_path):
    auto_next_v2_store = AutoNextV2Store(tmp_path / "music-cli.db")
    yield auto_next_v2_store
    auto_next_v2_store.close()


class TestStore:
    def test_embedding_round_trip(self, store):
        store.upsert_embedding("v1", "model/a", [1.0, 0.0, 0.5])
        store.upsert_embedding("v2", "model/a", [0.0, 1.0, 0.0])
        store.upsert_embedding("v1", "model/b", [9.0, 9.0, 9.0])
        assert store.get_embedding("v1", "model/a") == pytest.approx((1.0, 0.0, 0.5))
        assert store.has_embedding("v1", "model/a")
        assert not store.has_embedding("v1", "model/c")
        assert store.get_embedding("nope", "model/a") is None
        assert set(store.all_embeddings("model/a")) == {"v1", "v2"}
        assert store.embedding_count("model/a") == 2
        assert store.embedding_count() == 3

    def test_feedback_latest_rating_and_counts(self, store):
        store.record_feedback("a", "like")
        store.record_feedback("b", "dislike")
        store.record_feedback("a", "dislike")
        store.record_feedback("c", "like")
        store.record_feedback("c", "clear")
        store.record_feedback("a", "skip", listened_seconds=4.0, duration=200.0)
        assert store.latest_rating("a") == "dislike"
        assert store.latest_rating("b") == "dislike"
        assert store.latest_rating("c") is None
        assert store.latest_ratings() == {"a": "dislike", "b": "dislike"}
        assert store.rating_counts() == {"like": 0, "dislike": 2}
        events = store.feedback_events("a")
        assert [e.kind for e in events] == ["like", "dislike", "skip"]
        assert events[-1].listened_seconds == 4.0

    def test_purge_clears_everything(self, store):
        store.upsert_embedding("v1", "model/a", [1.0])
        store.record_feedback("v1", "like")
        store.purge()
        assert store.embedding_count() == 0
        assert store.feedback_events() == []
        assert store.latest_ratings() == {}


class TestSchemaMigration:
    def test_v2_database_upgrades_to_v3(self, tmp_path):
        path = tmp_path / "music-cli.db"
        conn = open_db(path)
        ensure_schema(conn, version=2)
        conn.close()
        assert sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == 2

        conn = open_db(path)
        ensure_schema(conn)
        conn.commit()
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        conn.close()
        assert version == SCHEMA_VERSION == 3
        assert {"track_embeddings", "feedback_events"} <= tables


class TestModelPlumbing:
    def test_chunk_starts_within_bounds(self):
        starts = auto_next_v2_model.chunk_starts(200.0)
        assert len(starts) == 3
        assert all(0 <= s <= 190.0 for s in starts)
        assert auto_next_v2_model.chunk_starts(8.0) == [0.0]

    def test_select_chunks(self):
        samples = tuple(float(i) for i in range(48000 * 30))
        chunks = auto_next_v2_model.select_chunks(samples)
        assert len(chunks) == 3
        assert all(len(chunk) == 48000 * 10 for chunk in chunks)
        assert auto_next_v2_model.select_chunks(()) == []

    def test_decode_audio_with_ffmpeg(self, tmp_path):
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available")
        wav_path = tmp_path / "tone.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(22050)
            wav.writeframes(b"\x00\x10" * 22050)  # 1 s of tone
        samples = auto_next_v2_model.decode_audio(wav_path)
        assert isinstance(samples, array.array)  # not a tuple of Python floats
        assert len(samples) > 40000  # resampled to 48 kHz, roughly 1 s

    def test_model_is_downloaded_check(self, tmp_path):
        assert not auto_next_v2_model.model_is_downloaded(tmp_path)
        (tmp_path / "config.json").write_text("{}")
        assert auto_next_v2_model.model_is_downloaded(tmp_path)

    def test_ensure_downloads_pinned_snapshot(self, tmp_path, monkeypatch):
        calls = []

        def fake_snapshot_download(repo_id, revision, local_dir):
            calls.append((repo_id, revision, local_dir))
            (tmp_path / "config.json").write_text("{}")

        fake = types.ModuleType("huggingface_hub")
        fake.snapshot_download = fake_snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

        target = auto_next_v2_model.ensure_model_downloaded(tmp_path)
        assert target == tmp_path
        assert calls == [
            (
                auto_next_v2_model.MODEL_ID,
                auto_next_v2_model.MODEL_REVISION,
                str(tmp_path),
            )
        ]
        # Second call is a no-op: the checkpoint is already present.
        auto_next_v2_model.ensure_model_downloaded(tmp_path)
        assert len(calls) == 1

    def test_failed_download_propagates(self, tmp_path, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("network down")

        fake = types.ModuleType("huggingface_hub")
        fake.snapshot_download = boom
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
        with pytest.raises(RuntimeError, match="network down"):
            auto_next_v2_model.ensure_model_downloaded(tmp_path)

    def test_missing_dependencies(self, monkeypatch):
        monkeypatch.setattr(
            auto_next_v2_model.importlib.util,
            "find_spec",
            lambda name: None if name == "torch" else object(),
        )
        assert auto_next_v2_model.missing_auto_next_v2_dependencies() == ["torch"]


class TestIdleUnload:
    def test_clap_embedder_unloads_after_idle(self, tmp_path):
        embedder = auto_next_v2_model.ClapEmbedder(tmp_path)
        embedder._model = object()
        embedder._last_used_at = time.monotonic() - 1000
        assert embedder.unload_if_idle(300) is True
        assert embedder._model is None
        assert embedder._last_used_at is None

    def test_clap_embedder_keeps_model_when_recently_used(self, tmp_path):
        embedder = auto_next_v2_model.ClapEmbedder(tmp_path)
        embedder._model = object()
        embedder._last_used_at = time.monotonic()
        assert embedder.unload_if_idle(300) is False
        assert embedder._model is not None

    def test_unload_if_idle_never_loads(self, tmp_path):
        # Nothing loaded: the idle check must not trigger a load/download.
        embedder = auto_next_v2_model.ClapEmbedder(tmp_path)
        assert embedder.unload_if_idle(0) is False
        assert embedder._model is None

    def test_engine_delegates_unload_if_idle(self, store):
        class StubEmbedder(FakeEmbedder):
            def __init__(self):
                super().__init__()
                self.idle_calls = []

            def unload_if_idle(self, idle_seconds):
                self.idle_calls.append(idle_seconds)
                return True

        stub = StubEmbedder()
        engine = AutoNextV2Engine(store, stub)
        assert engine.unload_if_idle(42) is True
        assert stub.idle_calls == [42]

    def test_engine_unload_if_idle_without_support(self, store):
        engine = AutoNextV2Engine(store, FakeEmbedder())
        assert engine.unload_if_idle(0) is False

    def test_unload_wait_false_skips_busy_inference(self, tmp_path):
        embedder = auto_next_v2_model.ClapEmbedder(tmp_path)
        embedder._model = object()
        embedder._inference_lock.acquire()
        try:
            # Quit/disable must not stall behind a running forward pass.
            assert embedder.unload(wait=False) is False
            assert embedder._model is not None
        finally:
            embedder._inference_lock.release()
        assert embedder.unload(wait=True) is True
        assert embedder._model is None

    def test_terminate_active_decodes_signals_registered(self):
        class FakeProc:
            def __init__(self):
                self.terminated = False

            def terminate(self):
                self.terminated = True

        proc = FakeProc()
        auto_next_v2_model._register_decode(proc)
        try:
            assert auto_next_v2_model.terminate_active_decodes() == 1
            assert proc.terminated is True
        finally:
            auto_next_v2_model._unregister_decode(proc)

    def test_engine_unload_forwards_wait(self, store):
        class StubEmbedder(FakeEmbedder):
            def __init__(self):
                super().__init__()
                self.unload_waits = []

            def unload(self, *, wait=True):
                self.unload_waits.append(wait)
                return True

        stub = StubEmbedder()
        engine = AutoNextV2Engine(store, stub)
        assert engine.unload(wait=False) is True
        assert stub.unload_waits == [False]

    def test_engine_unload_without_embedder_support(self, store):
        engine = AutoNextV2Engine(store, FakeEmbedder())
        assert engine.unload(wait=False) is False


class FakeEmbedder:
    model_id = "fake-model"

    def __init__(self):
        self.calls = []

    def embed_file(self, path):
        self.calls.append(str(path))
        return [1.0, 0.0]


class TestBackfill:
    def test_backfill_skips_indexed_and_stops_when_disabled(self, store, tmp_path):
        store.upsert_embedding("done", "fake-model", [0.0, 1.0])
        embedder = FakeEmbedder()
        enabled = {"on": True}

        def is_enabled():
            # Disable after the first embedding lands.
            if len(embedder.calls) >= 1:
                enabled["on"] = False
            return enabled["on"]

        pairs = [
            ("done", tmp_path / "done.m4a"),
            ("todo1", tmp_path / "todo1.m4a"),
            ("todo2", tmp_path / "todo2.m4a"),
        ]
        embedded = backfill_embeddings(pairs, store, embedder, is_enabled=is_enabled)
        assert embedded == 1
        assert embedder.calls == [str(tmp_path / "todo1.m4a")]
        assert store.has_embedding("todo1", "fake-model")
        assert not store.has_embedding("todo2", "fake-model")

    def test_backfill_survives_undecodable_files(self, store, tmp_path):
        class PickyEmbedder(FakeEmbedder):
            def embed_file(self, path):
                self.calls.append(str(path))
                if "bad" in str(path):
                    raise RuntimeError("nope")
                return [1.0, 0.0]

        embedder = PickyEmbedder()
        pairs = [("bad", tmp_path / "bad.m4a"), ("good", tmp_path / "good.m4a")]
        embedded = backfill_embeddings(pairs, store, embedder, is_enabled=lambda: True)
        assert embedded == 1
        assert store.has_embedding("good", "fake-model")
