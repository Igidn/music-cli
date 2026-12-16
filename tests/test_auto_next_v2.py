"""Auto-next v2: ranker maths, store, schema migration, model plumbing.

Everything hermetic: synthetic vectors, tmp-path databases, a fake
``huggingface_hub`` module, and a fake embedder. No network, no torch.
"""

from __future__ import annotations

import array
import math
import shutil
import sqlite3
import sys
import time
import types
import wave
from pathlib import Path
from typing import ClassVar

import pytest

from music_cli.auto_next_v2 import model as auto_next_v2_model
from music_cli.auto_next_v2.engine import AutoNextV2Engine, backfill_embeddings
from music_cli.auto_next_v2.rank import (
    GENRE_MIN_REFERENCE,
    GENRE_MIN_SIMILARITY,
    GENRE_SIMILARITY_MARGIN,
    GENRE_Z_THRESHOLD,
    SKIP_HALF_LIFE_SECONDS,
    FeedbackEvent,
    cosine,
    diversify_scored,
    latest_ratings,
    latest_recommendations,
    normalize,
    pick_auto_next_v2,
    preference_vector,
    rank_candidates,
    ranked_auto_next_v2_picks,
    same_genre_ids,
    scored_auto_next_v2_picks,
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


class TestSameGenreIds:
    EMBEDDINGS: ClassVar = {
        "cur": (1.0, 0.0),
        "close": (0.99, 0.14106),  # cos ~0.990 to cur
        "near": (0.9, 0.43589),  # cos ~0.900 to cur
        "orthogonal": (0.0, 1.0),
        "opposite": (-1.0, 0.0),
    }

    def test_constants(self):
        assert SKIP_HALF_LIFE_SECONDS == 7 * 24 * 3600.0
        assert GENRE_MIN_SIMILARITY == 0.55
        assert GENRE_SIMILARITY_MARGIN == 0.12
        assert GENRE_Z_THRESHOLD == 1.0
        assert GENRE_MIN_REFERENCE == 8

    def test_close_neighbours_kept_other_genre_filtered(self):
        # Only four reference tracks (< GENRE_MIN_REFERENCE): the fixed
        # margin applies, cutoff = 0.99 - 0.12 = 0.87, so close/near survive
        # and orthogonal/opposite do not.
        result = same_genre_ids(
            self.EMBEDDINGS,
            "cur",
            ["orthogonal", "close", "opposite", "near"],
        )
        assert result == ["close", "near"]

    def test_small_store_falls_back_to_margin(self):
        # Fewer than GENRE_MIN_REFERENCE embedded tracks: no reliable spread
        # to standardise against, so the fixed margin applies and both
        # neighbours survive (a z-score over two values would drop "b").
        embeddings = {
            "cur": (1.0, 0.0),
            "a": (0.6, math.sqrt(1 - 0.6**2)),  # cos 0.6
            "b": (0.56, math.sqrt(1 - 0.56**2)),  # cos 0.56
        }
        assert same_genre_ids(embeddings, "cur", ["a", "b"]) == ["a", "b"]

    def test_current_itself_excluded_from_similarities_and_result(self):
        embeddings = {
            **self.EMBEDDINGS,
            "edge": (0.875, 0.48412),  # cos ~0.875 to cur
        }
        result = same_genre_ids(embeddings, "cur", ["cur", "edge", "near", "close"])
        # Cur is never returned, and it is excluded from the reference
        # distribution too: its 1.0 similarity would otherwise skew the
        # mean/spread upward.
        assert result == ["edge", "near", "close"]

    def test_missing_current_returns_present_candidates_unchanged(self):
        result = same_genre_ids(
            self.EMBEDDINGS,
            "missing",
            ["orthogonal", "missing", "close", "nope"],
        )
        assert result == ["orthogonal", "close"]

    def test_current_without_vector_returns_present_candidates(self):
        embeddings = {**self.EMBEDDINGS, "cur": ()}
        result = same_genre_ids(embeddings, "cur", ["orthogonal", "near"])
        assert result == ["orthogonal", "near"]

    def test_order_stable_and_deduplicated(self):
        result = same_genre_ids(
            self.EMBEDDINGS, "missing", ["near", "close", "near", "close", "near"]
        )
        assert result == ["near", "close"]
        # And in the gating branch the original order is preserved too.
        gated = same_genre_ids(
            self.EMBEDDINGS, "cur", ["near", "close", "near", "orthogonal"]
        )
        assert gated == ["near", "close"]

    def test_min_floor_blocks_unrelated_when_best_similarity_is_low(self):
        embeddings = {
            "cur": (1.0, 0.0),
            "weak": (0.4, 0.91652),  # cos 0.4 — below the 0.55 floor
            "orthogonal": (0.0, 1.0),
        }
        # top - margin = 0.28 would pass "weak"; the floor must not.
        assert same_genre_ids(embeddings, "cur", ["weak", "orthogonal"]) == []

    def test_compressed_clap_like_similarities_still_separate_genres(self):
        # Real CLAP audio cosines are compressed high: across a library,
        # similarity to one track clusters around ~0.82 with sd ~0.07, so
        # the old fixed margin (top - 0.12) let almost everything through.
        def vector(cosine_to_current: float) -> tuple[float, float]:
            return (
                cosine_to_current,
                math.sqrt(max(0.0, 1.0 - cosine_to_current**2)),
            )

        reference = (0.923, 0.9, 0.88, 0.85, 0.833, 0.81, 0.79, 0.77, 0.74, 0.7)
        embeddings = {"cur": (1.0, 0.0)}
        embeddings.update(
            {f"ref{index}": vector(value) for index, value in enumerate(reference)}
        )
        embeddings["other_genre"] = vector(0.833)
        embeddings["same_genre"] = vector(0.9)
        # top - margin = 0.803 would keep both; the z-score cutoff (~0.88)
        # keeps only the genuine neighbour.
        assert same_genre_ids(embeddings, "cur", ["other_genre", "same_genre"]) == [
            "same_genre"
        ]

    def test_no_present_candidates(self):
        assert same_genre_ids(self.EMBEDDINGS, "cur", []) == []
        assert same_genre_ids(self.EMBEDDINGS, "cur", ["nope"]) == []
        assert same_genre_ids({}, "cur", ["close"]) == []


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

    def test_completed_then_disliked_does_not_pull_query(self):
        embeddings = {"hated": (1.0, 0.0), "liked": (0.0, 1.0)}
        events = [
            event("hated", "complete"),
            event("hated", "dislike"),
            event("liked", "like"),
        ]
        query = preference_vector(embeddings, events, now=NOW)
        assert query == pytest.approx((0.0, 1.0))

    def test_cleared_track_keeps_completion_evidence(self):
        # Clearing removes the rating but not the completion: the cleared
        # track's (max) completion weight still pulls the query.
        embeddings = {"done": (1.0, 0.0), "liked": (0.0, 1.0)}
        events = [
            event("done", "like"),
            event("done", "clear"),
            event("done", "complete"),
            event("liked", "like"),
        ]
        query = preference_vector(embeddings, events, now=NOW)
        assert 0 < query[0] < query[1]

    def test_repeated_completions_equal_one_max_weight(self):
        embeddings = {"done": (1.0, 0.0), "liked": (0.0, 1.0)}
        single = preference_vector(
            embeddings,
            [event("liked", "like"), event("done", "complete")],
            now=NOW,
        )
        repeated = preference_vector(
            embeddings,
            [event("liked", "like")] + [event("done", "complete") for _ in range(5)],
            now=NOW,
        )
        assert repeated == pytest.approx(single)
        # One completion weighs 0.5 against the like's 1.0.
        assert single == pytest.approx((0.5 / 1.25**0.5, 1.0 / 1.25**0.5))

    def test_liked_and_completed_not_double_weighted(self):
        embeddings = {"track": (1.0, 0.0), "anchor": (0.0, 1.0)}
        events = [
            event("track", "complete"),
            event("track", "like"),
            event("anchor", "like"),
        ]
        query = preference_vector(embeddings, events, now=NOW)
        # Track contributes only its full like weight (1.0), not 1.0 + 0.5.
        assert query == pytest.approx((0.5**0.5, 0.5**0.5))


class TestRecommendationFeedback:
    def test_latest_recommendation_mark_wins(self):
        events = [
            event("a", "rec_good"),
            event("b", "rec_bad"),
            event("a", "rec_bad"),  # later mark wins
            event("b", "skip"),  # implicit events are not marks
        ]
        assert latest_recommendations(events) == {"a": "rec_bad", "b": "rec_bad"}

    def test_rec_good_is_a_weak_positive(self):
        embeddings = {"good": (1.0, 0.0)}
        query = preference_vector(embeddings, [event("good", "rec_good")], now=NOW)
        assert query == pytest.approx((1.0, 0.0))

    def test_rec_good_does_not_double_count_a_like(self):
        embeddings = {"good": (1.0, 0.0)}
        liked = preference_vector(embeddings, [event("good", "like")], now=NOW)
        both = preference_vector(
            embeddings,
            [event("good", "like"), event("good", "rec_good")],
            now=NOW,
        )
        assert both == pytest.approx(liked)

    def test_rec_good_ignored_for_disliked_track(self):
        embeddings = {"bad": (1.0, 0.0), "liked": (0.0, 1.0)}
        events = [
            event("bad", "rec_good"),
            event("bad", "dislike"),
            event("liked", "like"),
        ]
        assert preference_vector(embeddings, events, now=NOW) == pytest.approx(
            (0.0, 1.0)
        )

    def test_rec_bad_suppresses_completion_positive(self):
        embeddings = {"done": (1.0, 0.0), "liked": (0.0, 1.0)}
        events = [
            event("done", "complete"),
            event("done", "rec_bad"),
            event("liked", "like"),
        ]
        assert preference_vector(embeddings, events, now=NOW) == pytest.approx(
            (0.0, 1.0)
        )

    def test_rec_bad_demotes_similar_candidate(self):
        # cand beats clean on cos-to-query alone (.95 > .90) but sits much
        # closer to the bad pick (.82 vs .19), so the rec_bad alpha penalty
        # flips the order.
        embeddings = {
            "anchor": (1.0, 0.0),
            "bad": (0.6, 0.8),
            "cand": (0.95, 0.3122),
            "clean": (0.9, -0.4359),
        }
        events = [event("anchor", "like"), event("bad", "rec_bad")]
        penalised = dict(scored_auto_next_v2_picks(embeddings, events, now=NOW))
        unpenalised = dict(
            scored_auto_next_v2_picks(embeddings, [event("anchor", "like")], now=NOW)
        )
        assert penalised["cand"] < unpenalised["cand"]
        assert penalised["cand"] < penalised["clean"]
        assert unpenalised["cand"] > unpenalised["clean"]

    def test_rec_bad_ignored_for_liked_track(self):
        embeddings = {"fav": (0.9, 0.4359), "other": (0.8, 0.6)}
        events = [
            event("fav", "like"),
            event("fav", "rec_bad"),
            event("other", "like"),
        ]
        ranked = scored_auto_next_v2_picks(embeddings, events, now=NOW)
        assert ranked[0][0] == "fav"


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

    def test_candidates_below_liked_floor_are_removed(self):
        # Two likes set the floor: the least similar like sits at cosine
        # 0.9 to the query, so the floor is 0.9 - LIKED_FLOOR_MARGIN (0.8).
        # "near" (0.85) survives, "bad" (0.7) is dropped instead of merely
        # ranked last; both liked tracks survive (protected, and above the
        # floor by construction).
        embeddings = {
            "liked-a": (1.0, 0.0),
            "liked-b": (0.9, 0.4359),
            "near": (0.85, 0.5268),
            "bad": (0.7, 0.7141),
        }
        ranked = rank_candidates(
            embeddings,
            (1.0, 0.0),
            ratings={"liked-a": "like", "liked-b": "like"},
        )
        ids = [vid for vid, _ in ranked]
        assert ids == ["liked-a", "liked-b", "near"]

    def test_liked_floor_needs_two_likes(self):
        # One like makes the query *be* that track: no relative floor yet.
        embeddings = {"liked": (1.0, 0.0), "unrelated": (0.0, 1.0)}
        ranked = rank_candidates(embeddings, (1.0, 0.0), ratings={"liked": "like"})
        assert [vid for vid, _ in ranked] == ["liked", "unrelated"]

    def test_liked_floor_end_to_end_drops_unliked_candidates(self):
        embeddings = {
            "liked-a": (1.0, 0.0),
            "liked-b": (1.0, 0.3),
            "good": (1.0, 0.15),
            "bad": (0.2, 1.0),
        }
        events = [event("liked-a", "like"), event("liked-b", "like")]
        ids = ranked_auto_next_v2_picks(embeddings, events, now=NOW)
        assert "bad" not in ids
        assert set(ids) == {"liked-a", "liked-b", "good"}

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

    def test_negative_weights_scale_soft_penalty(self):
        embeddings = {"neg": (1.0, 0.0), "cand": (0.8, 0.6)}
        weighted = rank_candidates(
            embeddings,
            (1.0, 0.0),
            candidate_ids=["cand"],
            negative_weights={"neg": 0.5},
        )
        legacy = rank_candidates(
            embeddings,
            (1.0, 0.0),
            candidate_ids=["cand"],
            negative_video_ids=["neg"],
        )
        assert dict(weighted)["cand"] == pytest.approx(0.8 - 0.5 * 0.5 * 0.8)
        assert dict(legacy)["cand"] == pytest.approx(0.8 - 0.5 * 0.8)
        # An explicit dislike floors its weight at 1.0 even with a decayed
        # skip weight present for the same track.
        disliked = rank_candidates(
            embeddings,
            (1.0, 0.0),
            candidate_ids=["cand"],
            ratings={"neg": "dislike"},
            negative_weights={"neg": 0.5},
            dislike_threshold=0.99,
        )
        assert dict(disliked)["cand"] == pytest.approx(0.8 - 0.5 * 0.8)

    def test_skip_penalty_decays_with_seven_day_half_life(self):
        # Query is the liked anchor (0,1); "cand" is orthogonal to it but
        # identical to the skipped track, so its score is purely the
        # decayed skip penalty: -0.5 * w.
        embeddings = {
            "liked": (0.0, 1.0),
            "skipped": (1.0, 0.0),
            "cand": (1.0, 0.0),
        }

        def score_for(skip_at):
            scored = scored_auto_next_v2_picks(
                embeddings,
                [event("liked", "like"), event("skipped", "skip", at=skip_at)],
                candidate_ids=["cand"],
                now=NOW,
            )
            return dict(scored)["cand"]

        assert score_for(NOW) == pytest.approx(-0.5)
        assert score_for(NOW - SKIP_HALF_LIFE_SECONDS) == pytest.approx(-0.25)
        assert score_for(NOW - 2 * SKIP_HALF_LIFE_SECONDS) == pytest.approx(-0.125)
        # ~140 days: weight 0.5**20 < 1e-6, dropped entirely.
        assert score_for(NOW - 20 * SKIP_HALF_LIFE_SECONDS) == pytest.approx(
            0.0, abs=1e-9
        )

    def test_skipped_then_liked_track_no_longer_penalises_neighbours(self):
        # "x" was skipped then liked: the like supersedes the skip, so a
        # candidate similar to x is not penalised for resembling x. (The
        # liked-candidate protection alone would not cover "y" here.)
        embeddings = {
            "cur": (1.0, 0.0),
            "x": (1.0, 0.0),
            "y": (0.9, 0.43589),  # cos ~0.9 to x / to the query (x liked)
            "z": (0.0, 1.0),
        }
        events = [event("x", "skip"), event("x", "like")]
        scored = dict(
            scored_auto_next_v2_picks(
                embeddings,
                events,
                current_video_id="cur",
                candidate_ids=["y", "z"],
                now=NOW,
            )
        )
        assert scored["y"] == pytest.approx(0.9, abs=1e-3)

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

    def test_upsert_cancelled_by_predicate_stores_nothing(self, store):
        assert store.upsert_embedding("v1", "model/a", [1.0], should_store=lambda: True)
        assert store.has_embedding("v1", "model/a")
        assert not store.upsert_embedding(
            "v2", "model/a", [1.0], should_store=lambda: False
        )
        assert not store.has_embedding("v2", "model/a")
        # A cancelled write after a purge must not resurrect anything.
        store.purge()
        assert not store.upsert_embedding(
            "v1", "model/a", [1.0], should_store=lambda: False
        )
        assert store.embedding_count() == 0

    def test_upsert_cancelled_does_not_reopen_closed_store(self, store):
        store.upsert_embedding("v1", "model/a", [1.0])
        store.close()
        assert store._conn is None
        assert not store.upsert_embedding(
            "v2", "model/a", [1.0], should_store=lambda: False
        )
        assert store._conn is None

    def test_prune_implicit_feedback_keeps_explicit_rows(self, store):
        store.record_feedback("old-skip", "skip", created_at=NOW - 100)
        store.record_feedback("old-complete", "complete", created_at=NOW - 90)
        store.record_feedback("old-like", "like", created_at=NOW - 100)
        store.record_feedback("old-dislike", "dislike", created_at=NOW - 100)
        store.record_feedback("old-like", "clear", created_at=NOW - 80)
        store.record_feedback("recent-skip", "skip", created_at=NOW - 10)
        store.record_feedback("boundary-skip", "skip", created_at=NOW - 50)

        deleted = store.prune_implicit_feedback(before=NOW - 50)

        assert deleted == 2  # only the two old implicit rows (<, not <=)
        remaining = {(e.video_id, e.kind) for e in store.feedback_events()}
        assert ("old-skip", "skip") not in remaining
        assert ("old-complete", "complete") not in remaining
        assert ("recent-skip", "skip") in remaining
        assert ("boundary-skip", "skip") in remaining
        # Explicit rows are never pruned, however old.
        assert ("old-dislike", "dislike") in remaining
        assert ("old-like", "like") in remaining
        assert ("old-like", "clear") in remaining
        assert store.latest_ratings() == {"old-dislike": "dislike"}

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

    def test_model_key_includes_revision(self):
        expected = f"{auto_next_v2_model.MODEL_ID}@{auto_next_v2_model.MODEL_REVISION}"
        assert auto_next_v2_model.MODEL_KEY == expected
        assert auto_next_v2_model.ClapEmbedder.model_id == expected
        # The bare repo id is still what gets downloaded.
        assert auto_next_v2_model.MODEL_ID == "laion/clap-htsat-fused"

    def test_model_is_downloaded_check(self, tmp_path):
        model = auto_next_v2_model
        assert not model.model_is_downloaded(tmp_path)
        # A lone config.json is an interrupted download, not a model.
        (tmp_path / "config.json").write_text("{}")
        assert not model.model_is_downloaded(tmp_path)
        # Config + weights counts even without our marker.
        (tmp_path / "model.safetensors").write_bytes(b"x")
        assert model.model_is_downloaded(tmp_path)
        # Weights without a config do not count on their own.
        weights_only = tmp_path / "weights-only"
        weights_only.mkdir()
        (weights_only / "model.bin").write_bytes(b"x")
        assert not model.model_is_downloaded(weights_only)
        # The completion marker alone counts.
        marked = tmp_path / "marked"
        marked.mkdir()
        (marked / model.MODEL_COMPLETE_MARKER).write_text("")
        assert model.model_is_downloaded(marked)

    def _install_fake_hub(self, monkeypatch, fake_snapshot_download):
        fake = types.ModuleType("huggingface_hub")
        fake.snapshot_download = fake_snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    def test_ensure_downloads_pinned_snapshot_into_staging_then_swaps(
        self, tmp_path, monkeypatch
    ):
        calls = []

        def fake_snapshot_download(repo_id, revision, local_dir):
            calls.append((repo_id, revision, local_dir))
            local = Path(local_dir)
            local.mkdir(parents=True, exist_ok=True)
            (local / "config.json").write_text("{}")
            (local / "model.safetensors").write_bytes(b"x")

        self._install_fake_hub(monkeypatch, fake_snapshot_download)

        target_dir = tmp_path / "model"
        staging = tmp_path / ".model.partial"
        target = auto_next_v2_model.ensure_model_downloaded(target_dir)
        assert target == target_dir
        assert calls == [
            (
                auto_next_v2_model.MODEL_ID,
                auto_next_v2_model.MODEL_REVISION,
                str(staging),
            )
        ]
        assert (target_dir / "config.json").is_file()
        assert (target_dir / "model.safetensors").is_file()
        assert (target_dir / auto_next_v2_model.MODEL_COMPLETE_MARKER).is_file()
        assert not staging.exists()
        # Second call is a no-op: the checkpoint is already present.
        auto_next_v2_model.ensure_model_downloaded(target_dir)
        assert len(calls) == 1

    def test_ensure_redownloads_partial_config_only_target(self, tmp_path, monkeypatch):
        target_dir = tmp_path / "model"
        target_dir.mkdir()
        (target_dir / "config.json").write_text("{}")
        assert not auto_next_v2_model.model_is_downloaded(target_dir)

        calls = []

        def fake_snapshot_download(repo_id, revision, local_dir):
            calls.append(local_dir)
            local = Path(local_dir)
            local.mkdir(parents=True, exist_ok=True)
            (local / "config.json").write_text("{}")
            (local / "model.pt").write_bytes(b"x")

        self._install_fake_hub(monkeypatch, fake_snapshot_download)
        auto_next_v2_model.ensure_model_downloaded(target_dir)
        assert len(calls) == 1
        assert (target_dir / "model.pt").is_file()
        assert (target_dir / auto_next_v2_model.MODEL_COMPLETE_MARKER).is_file()
        assert not (tmp_path / ".model.partial").exists()
        assert auto_next_v2_model.model_is_downloaded(target_dir)

    def test_failed_download_propagates_and_leaves_no_target(
        self, tmp_path, monkeypatch
    ):
        def boom(**kwargs):
            raise RuntimeError("network down")

        self._install_fake_hub(monkeypatch, boom)
        target_dir = tmp_path / "model"
        with pytest.raises(RuntimeError, match="network down"):
            auto_next_v2_model.ensure_model_downloaded(target_dir)
        assert not target_dir.exists()
        assert not (tmp_path / ".model.partial").exists()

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

    def test_unload_if_idle_is_nonblocking_while_inference_busy(self, tmp_path):
        embedder = auto_next_v2_model.ClapEmbedder(tmp_path)
        embedder._model = object()
        embedder._last_used_at = time.monotonic() - 1000
        embedder._inference_lock.acquire()
        try:
            # The status heartbeat must not stall behind a forward pass:
            # busy inference defers the eviction instead of blocking.
            assert embedder.unload_if_idle(300) is False
            assert embedder._model is not None
        finally:
            embedder._inference_lock.release()
        assert embedder.unload_if_idle(300) is True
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


class TestEngineEmbedTrack:
    def test_embed_track_stores_and_returns_true(self, store, tmp_path):
        engine = AutoNextV2Engine(store, FakeEmbedder())
        assert engine.embed_track("v1", tmp_path / "v1.m4a") is True
        assert store.has_embedding("v1", "fake-model")

    def test_embed_track_cancelled_before_inference_never_embeds(self, store, tmp_path):
        embedder = FakeEmbedder()
        engine = AutoNextV2Engine(store, embedder)
        assert (
            engine.embed_track("v1", tmp_path / "v1.m4a", should_store=lambda: False)
            is False
        )
        assert embedder.calls == []
        assert not store.has_embedding("v1", "fake-model")

    def test_embed_track_cancelled_mid_inference_stores_nothing(self, store, tmp_path):
        enabled = {"on": True}

        class CancellingEmbedder(FakeEmbedder):
            def embed_file(self, path):
                self.calls.append(str(path))
                enabled["on"] = False  # disable lands during inference
                return [1.0, 0.0]

        embedder = CancellingEmbedder()
        engine = AutoNextV2Engine(store, embedder)
        result = engine.embed_track(
            "v1", tmp_path / "v1.m4a", should_store=lambda: enabled["on"]
        )
        assert result is False
        assert embedder.calls == [str(tmp_path / "v1.m4a")]  # inference ran...
        assert not store.has_embedding("v1", "fake-model")  # ...but not stored


class TestBackfill:
    def test_backfill_skips_indexed_and_stops_when_disabled_mid_inference(
        self, store, tmp_path
    ):
        store.upsert_embedding("done", "fake-model", [0.0, 1.0])
        enabled = {"on": True}

        class DisablingEmbedder(FakeEmbedder):
            def embed_file(self, path):
                self.calls.append(str(path))
                enabled["on"] = False  # disable lands during inference
                return [1.0, 0.0]

        embedder = DisablingEmbedder()
        pairs = [
            ("done", tmp_path / "done.m4a"),
            ("todo1", tmp_path / "todo1.m4a"),
            ("todo2", tmp_path / "todo2.m4a"),
        ]
        embedded = backfill_embeddings(
            pairs, store, embedder, is_enabled=lambda: enabled["on"]
        )
        # The in-flight result is NOT stored after the disable, so nothing
        # counts as embedded and no further inference starts.
        assert embedded == 0
        assert embedder.calls == [str(tmp_path / "todo1.m4a")]
        assert not store.has_embedding("todo1", "fake-model")
        assert not store.has_embedding("todo2", "fake-model")

    def test_backfill_stops_after_progress_disables(self, store, tmp_path):
        embedder = FakeEmbedder()
        enabled = {"on": True}

        def on_progress(index, total, video_id):
            enabled["on"] = False

        pairs = [
            ("todo1", tmp_path / "todo1.m4a"),
            ("todo2", tmp_path / "todo2.m4a"),
        ]
        embedded = backfill_embeddings(
            pairs,
            store,
            embedder,
            is_enabled=lambda: enabled["on"],
            on_progress=on_progress,
        )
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

    def test_backfill_reports_errors_via_on_error(self, store, tmp_path):
        class PickyEmbedder(FakeEmbedder):
            def embed_file(self, path):
                self.calls.append(str(path))
                if "bad" in str(path):
                    raise RuntimeError("nope")
                return [1.0, 0.0]

        embedder = PickyEmbedder()
        errors = []
        pairs = [("bad", tmp_path / "bad.m4a"), ("good", tmp_path / "good.m4a")]
        embedded = backfill_embeddings(
            pairs,
            store,
            embedder,
            is_enabled=lambda: True,
            on_error=lambda video_id, exc: errors.append((video_id, exc)),
        )
        assert embedded == 1
        assert store.has_embedding("good", "fake-model")
        assert len(errors) == 1
        assert errors[0][0] == "bad"
        assert isinstance(errors[0][1], RuntimeError)
        assert str(errors[0][1]) == "nope"
