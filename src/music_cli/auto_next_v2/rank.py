"""Auto-next v2 ranking: pure vector maths over track embeddings.

No model, no I/O, no third-party imports — everything here is unit-tested
with synthetic vectors. The session assembles the inputs (embeddings,
feedback events, latest ratings, recently played ids) from the auto-next-v2 store
and asks :func:`rank_candidates` / :func:`pick_auto_next_v2` for a winner.

Preference model: the query vector is built from **positives only**
(explicit likes at weight 1.0, recommendation-good marks at 0.75, natural
completions at a decaying 0.5). Dislikes and skips deliberately do not
enter the vector — with several similar dislikes they can rotate it away
from the whole liked cluster (the reported negative-score-for-a-liked-track
bug). Negatives act at candidate level instead: a soft penalty plus the
hard dislike filter in :func:`rank_candidates` (skips, dislikes and
recommendation-bad marks). With no usable positive feedback the query falls
back to the last played track's embedding, i.e. "radio off this track, by
sound". Explicitly liked candidates are protected from the negative
penalties and the hard filter (an explicit like outranks inferred
similarity to a disliked track); the recent-play fatigue penalty still
applies to them.

On top of the ranking, a candidate that scores clearly below *what the user
already liked* is dropped instead of merely ranked last: once at least two
liked tracks have embeddings, everything further than
:data:`LIKED_FLOOR_MARGIN` below the least similar liked track is removed
(the liked-floor filter in :func:`rank_candidates`). Ranked-last bad tracks
still get played when the pool is short, which defeats the point of the
preference model.

:func:`rank_candidates` scores a (session-restricted) candidate pool; the
session restricts candidates to the current YouTube queue plus liked
tracks, applies its own same-artist penalty, then
:func:`diversify_scored` greedily re-ranks the top :data:`DIVERSITY_TOP_N`
by maximal marginal relevance so near-duplicate picks do not cluster.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

# Feedback weights (spec decision 5). Only positives enter the preference
# vector; dislikes/skips are candidate-level penalties (see NEGATIVE_PENALTY).
LIKE_WEIGHT = 1.0
COMPLETE_WEIGHT = 0.5
COMPLETE_HALF_LIFE_SECONDS = 30 * 24 * 3600.0
SKIP_HALF_LIFE_SECONDS = 7 * 24 * 3600.0
# Recommendation-quality feedback (rec_good/rec_bad): weak exemplar weights
# that steer the ranker without touching the track's like/dislike rating.
RECOMMEND_GOOD_WEIGHT = 0.75
RECOMMEND_BAD_WEIGHT = 0.75

# Label-free "same genre" neighbourhood (see same_genre_ids). CLAP audio
# cosines are compressed high (unrelated music still sits around 0.8), so a
# fixed margin barely filters anything: a candidate must be
# GENRE_Z_THRESHOLD standard deviations above the mean similarity of the
# whole embedding store to the current track. GENRE_MIN_SIMILARITY stays as
# an absolute floor and GENRE_SIMILARITY_MARGIN as the fallback cutoff when
# the store is too small (or too uniform) to estimate a spread.
GENRE_MIN_SIMILARITY = 0.55
GENRE_SIMILARITY_MARGIN = 0.12
# One standard deviation above the mean keeps roughly the top 10-15% of a
# real library (a coherent same-genre cluster for CLAP); 0.5 kept ~a third
# and let clearly unrelated liked tracks through.
GENRE_Z_THRESHOLD = 1.0
# Below this many embedded tracks the mean/spread estimate is too noisy to
# trust, so the fixed margin is used instead (early in a library's life the
# store is tiny anyway).
GENRE_MIN_REFERENCE = 8

# Scoring knobs (spec decision 7).
NEGATIVE_PENALTY = 0.5  # alpha: max cosine to a negative exemplar
RECENT_PENALTY = 0.3  # beta: max cosine to a recently played track
# Cosine above this to an explicit dislike => filtered out. NOTE: this is a
# v1 conservative value, uncalibrated for real CLAP cosines — it needs
# calibration against actual embeddings from users' caches before trusting
# it; do not treat 0.9 as a measured constant.
DISLIKE_HARD_THRESHOLD = 0.9
# Hard floor derived from the user's own likes: a candidate whose cosine to
# the preference vector sits more than this far below the least similar
# explicitly liked track is removed outright instead of being ranked last
# (a low-ranked track still plays whenever the pool runs short). Like
# DISLIKE_HARD_THRESHOLD this margin is a v1 value, uncalibrated for real
# CLAP cosines; CLAP cosines are compressed, so it is deliberately small.
# The floor needs at least two liked tracks with embeddings: with a single
# like the preference vector *is* that track, so "below the liked track"
# would mean "anything that is not a near-duplicate" — meaningless.
LIKED_FLOOR_MARGIN = 0.1
LIKED_FLOOR_MIN_LIKES = 2
# Greedy diversity (MMR) over the top scored candidates: each next pick
# maximises score - DIVERSITY_LAMBDA * (max cosine to already-selected).
DIVERSITY_LAMBDA = 0.25
DIVERSITY_TOP_N = 15

FEEDBACK_KINDS = ("like", "dislike", "clear", "skip", "complete")
EXPLICIT_KINDS = ("like", "dislike", "clear")


@dataclass(frozen=True)
class FeedbackEvent:
    """One row of the append-only feedback log."""

    video_id: str
    kind: str
    listened_seconds: float | None = None
    duration: float | None = None
    created_at: float = 0.0


Vector = Sequence[float]


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity; 0.0 when either vector is zero or lengths differ."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def normalize(vector: Vector) -> tuple[float, ...]:
    """L2-normalise; a zero vector stays zero."""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(x / norm for x in vector)


def latest_ratings(events: Iterable[FeedbackEvent]) -> dict[str, str]:
    """Latest explicit rating per track: ``like`` supersedes ``dislike`` and
    vice versa; a ``clear`` event removes the rating entirely."""
    ratings: dict[str, str] = {}
    for event in events:
        if event.kind == "like":
            ratings[event.video_id] = "like"
        elif event.kind == "dislike":
            ratings[event.video_id] = "dislike"
        elif event.kind == "clear":
            ratings.pop(event.video_id, None)
    return ratings


def latest_recommendations(events: Iterable[FeedbackEvent]) -> dict[str, str]:
    """Latest recommendation-quality mark per track: ``rec_good`` or ``rec_bad``.

    Separate from :func:`latest_ratings`: these never change a track's
    like/dislike state, they only tell the ranker whether the picks it
    made were good ones.
    """
    marks: dict[str, str] = {}
    for event in events:
        if event.kind in ("rec_good", "rec_bad"):
            marks[event.video_id] = event.kind
    return marks


def liked_score_floor(
    embeddings: Mapping[str, Vector],
    query: Vector,
    ratings: Mapping[str, str],
    *,
    margin: float = LIKED_FLOOR_MARGIN,
    min_likes: int = LIKED_FLOOR_MIN_LIKES,
) -> float | None:
    """Score floor implied by the tracks the user explicitly liked.

    ``min(cos(like, query)) - margin`` over the liked tracks that have an
    embedding, i.e. one notch below the least similar thing the user said
    they liked. Returns ``None`` (no floor) with fewer than ``min_likes``
    such tracks: a single like makes the query *be* that track, so every
    other track would sit "below" it by construction.
    """
    similarities = [
        cosine(embeddings[video_id], query)
        for video_id, rating in ratings.items()
        if rating == "like" and video_id in embeddings
    ]
    if len(similarities) < min_likes:
        return None
    return min(similarities) - margin


def _decayed_weight(
    weight: float, half_life_seconds: float, created_at: float, now: float
) -> float:
    """``weight`` decayed by the age of the event (future events: no decay)."""
    age = max(0.0, now - created_at)
    return weight * 0.5 ** (age / half_life_seconds)


def _complete_weight(created_at: float, now: float) -> float:
    return _decayed_weight(COMPLETE_WEIGHT, COMPLETE_HALF_LIFE_SECONDS, created_at, now)


def _unique_ids(video_ids: Iterable[str]) -> list[str]:
    """Order-stable de-duplication."""
    seen: set[str] = set()
    unique: list[str] = []
    for video_id in video_ids:
        if video_id not in seen:
            seen.add(video_id)
            unique.append(video_id)
    return unique


def _genre_cutoff(
    embeddings: Mapping[str, Vector],
    current_video_id: str,
    current_vector: Vector,
    similarities: Mapping[str, float],
    margin: float,
) -> float:
    """Adaptive same-genre cutoff for one current track.

    Distribution-relative because CLAP audio cosines are compressed high:
    the cutoff is ``mean + GENRE_Z_THRESHOLD * sd`` of the similarities
    from the current track to the whole embedding store. Falls back to
    ``top - margin`` when the store cannot estimate a spread (fewer than
    :data:`GENRE_MIN_REFERENCE` reference tracks, or every similarity
    identical).
    """
    reference = [
        cosine(current_vector, vector)
        for video_id, vector in embeddings.items()
        if video_id != current_video_id and vector
    ]
    if len(reference) >= GENRE_MIN_REFERENCE:
        mean = sum(reference) / len(reference)
        spread = math.sqrt(
            sum((value - mean) ** 2 for value in reference) / len(reference)
        )
        if spread > 1e-9:
            return mean + GENRE_Z_THRESHOLD * spread
    return max(similarities.values()) - margin


def same_genre_ids(
    embeddings: Mapping[str, Vector],
    current_video_id: str,
    candidate_ids: Iterable[str],
    *,
    min_similarity: float = GENRE_MIN_SIMILARITY,
    margin: float = GENRE_SIMILARITY_MARGIN,
) -> list[str]:
    """Candidates in the current track's embedding-space genre neighbourhood.

    Label-free gating: no genre metadata is consulted. Candidates are
    de-duplicated (order-stable) and restricted to ids that have an
    embedding; the current track itself is never returned. When the
    current track has no embedding vector, gating is impossible, so the
    present candidates are returned unchanged (still de-duplicated and
    order-stable). Otherwise the cutoff is distribution-relative:
    ``max(min_similarity, mean + GENRE_Z_THRESHOLD * sd)`` over the
    similarities from the current track to the whole embedding store (see
    :func:`_genre_cutoff`) — with compressed CLAP cosines a fixed margin
    barely filters, while a z-score keeps only the genuine neighbourhood.
    """
    present = [
        video_id for video_id in _unique_ids(candidate_ids) if embeddings.get(video_id)
    ]
    current_vector = embeddings.get(current_video_id)
    if not current_vector:
        return [video_id for video_id in present if video_id != current_video_id]
    similarities: dict[str, float] = {}
    for video_id in present:
        if video_id == current_video_id:
            continue
        similarities[video_id] = cosine(current_vector, embeddings[video_id])
    if not similarities:
        return []
    cutoff = max(
        min_similarity,
        _genre_cutoff(
            embeddings, current_video_id, current_vector, similarities, margin
        ),
    )
    return [
        video_id
        for video_id in present
        if video_id in similarities and similarities[video_id] >= cutoff
    ]


def preference_vector(
    embeddings: Mapping[str, Vector],
    events: Iterable[FeedbackEvent],
    *,
    fallback_video_id: str = "",
    now: float | None = None,
) -> tuple[float, ...] | None:
    """Positive-only query vector: normalize(sum(w*pos)).

    Latest explicit likes contribute at full weight (no decay); a track
    marked as a good recommendation contributes :data:`RECOMMEND_GOOD_WEIGHT`
    (never for a track whose latest rating is ``dislike``); each other
    track's completions contribute only their strongest decaying
    :data:`COMPLETE_WEIGHT` (30-day half-life), and never for a track whose
    latest rating is ``like``/``dislike`` or whose latest recommendation mark
    is ``rec_bad``. Positive evidence is max-aggregated per track, so a
    track cannot be counted twice (like 1.0 > rec_good 0.75 > completion
    0.5). Dislikes and skips are ignored here by design (see the module
    docstring) — they act as candidate-level penalties in
    :func:`rank_candidates`. Tracks without an embedding are ignored.
    Returns ``None`` when there are no usable positives and no fallback
    embedding.
    """
    now = time.time() if now is None else now
    event_list = list(events)
    ratings = latest_ratings(event_list)
    recommendations = latest_recommendations(event_list)
    totals: list[float] | None = None

    def add(video_id: str, weight: float) -> None:
        nonlocal totals
        vector = embeddings.get(video_id)
        if vector is None:
            return
        if totals is None:
            totals = [0.0] * len(vector)
        if len(vector) != len(totals):
            return
        for i, value in enumerate(vector):
            totals[i] += weight * value

    positive_weights: dict[str, float] = {}

    def add_positive(video_id: str, weight: float) -> None:
        if weight > positive_weights.get(video_id, 0.0):
            positive_weights[video_id] = weight

    for video_id, rating in ratings.items():
        if rating == "like":
            add_positive(video_id, LIKE_WEIGHT)
    for video_id, mark in recommendations.items():
        if mark == "rec_good" and ratings.get(video_id) != "dislike":
            add_positive(video_id, RECOMMEND_GOOD_WEIGHT)
    # Completion evidence per track is its single strongest (latest)
    # decayed completion, not a sum over every completion — repeated plays
    # must not outweigh an explicit like arbitrarily. Tracks whose latest
    # explicit rating is "like" already contribute at full weight, and
    # tracks whose latest rating is "dislike" must not pull the query at
    # all, so neither adds completion weight. A cleared rating leaves no
    # entry in ``ratings``, so cleared tracks keep their completion
    # evidence. A track marked as a bad recommendation does not add it
    # either.
    completion_weights: dict[str, float] = {}
    for event in event_list:
        if event.kind != "complete":
            continue
        if ratings.get(event.video_id) in ("like", "dislike"):
            continue
        if recommendations.get(event.video_id) == "rec_bad":
            continue
        weight = _complete_weight(event.created_at, now)
        if weight > completion_weights.get(event.video_id, 0.0):
            completion_weights[event.video_id] = weight
    for video_id, weight in completion_weights.items():
        add_positive(video_id, weight)
    for video_id, weight in positive_weights.items():
        add(video_id, weight)

    if totals is not None:
        norm = math.sqrt(sum(x * x for x in totals))
        if norm > 1e-9:
            return tuple(x / norm for x in totals)
    fallback = embeddings.get(fallback_video_id)
    if fallback is None:
        return None
    normalized = normalize(fallback)
    return normalized if any(normalized) else None


def rank_candidates(
    embeddings: Mapping[str, Vector],
    query: Vector,
    *,
    current_video_id: str = "",
    candidate_ids: Iterable[str] | None = None,
    ratings: Mapping[str, str] | None = None,
    negative_video_ids: Iterable[str] = (),
    negative_weights: Mapping[str, float] | None = None,
    recent_video_ids: Iterable[str] = (),
    negative_penalty: float = NEGATIVE_PENALTY,
    recent_penalty: float = RECENT_PENALTY,
    dislike_threshold: float = DISLIKE_HARD_THRESHOLD,
    liked_floor_margin: float = LIKED_FLOOR_MARGIN,
) -> list[tuple[str, float]]:
    """Score candidates, best first.

    ``score = cos(c, q) - alpha*max_j (w_j * cos(c, neg_j)) - beta*max_k cos(c, recent_k)``.
    Negative exemplars are the ``negative_video_ids`` passed in (skips)
    **plus** every explicit dislike resolved from ``ratings`` — both attract
    the alpha penalty. ``negative_weights`` (e.g. decayed skip weights)
    scale their exemplar's term; an explicit dislike always weighs at
    least 1.0, an id in ``negative_video_ids`` with no entry in the mapping
    defaults to 1.0, and any other mapped id uses its mapped weight.
    Exact-id dislikes are always excluded, as is any
    other candidate whose cosine to an explicit dislike exceeds
    ``dislike_threshold`` (the conservative hard filter).

    Liked floor: once at least :data:`LIKED_FLOOR_MIN_LIKES` liked tracks
    have embeddings, a candidate whose cosine to ``query`` is more than
    ``liked_floor_margin`` below the least similar liked track is removed
    (see :func:`liked_score_floor`). The floor is taste, not repetition, so
    it is applied to the raw query similarity before the penalties.

    Explicit-like protection: a candidate whose latest rating is ``like``
    is exempt from the hard filter, the liked floor and the alpha penalty —
    an explicit like outranks inferred similarity to a disliked/skipped
    track. The recent-play penalty still applies. Returns
    ``(video_id, score)`` pairs
    sorted by descending score, ties broken by video id for determinism.

    ``candidate_ids=None`` scores every embedding (the original pool);
    otherwise only those ids are scored, while dislike/negative/recent
    exemplars are still resolved against the full ``embeddings`` mapping —
    the session restricts candidates to the live YouTube queue plus liked
    tracks, but the preference machinery needs the whole store.
    """
    ratings = ratings or {}
    disliked_ids = {vid for vid, rating in ratings.items() if rating == "dislike"}
    liked_ids = {vid for vid, rating in ratings.items() if rating == "like"}
    dislike_vectors = [embeddings[vid] for vid in disliked_ids if vid in embeddings]
    # Soft negatives = passed-in exemplars (skips) plus explicit dislikes,
    # each carrying a weight that scales its cosine term. Dislikes floor
    # at 1.0 even when a decayed skip weight exists for the same track.
    weights = dict(negative_weights or {})
    negative_exemplars: list[tuple[Vector, float]] = []
    for vid in _unique_ids([*negative_video_ids, *weights, *disliked_ids]):
        vector = embeddings.get(vid)
        if vector is None:
            continue
        if vid in disliked_ids:
            weight = max(1.0, weights.get(vid, 0.0))
        elif vid in weights:
            weight = weights[vid]
        else:
            weight = 1.0
        negative_exemplars.append((vector, weight))
    recent_vectors = [embeddings[vid] for vid in recent_video_ids if vid in embeddings]
    floor = liked_score_floor(embeddings, query, ratings, margin=liked_floor_margin)
    if candidate_ids is None:
        pool = list(embeddings)
    else:
        pool = [vid for vid in _unique_ids(candidate_ids) if vid in embeddings]
    scored: list[tuple[str, float]] = []
    for video_id in pool:
        vector = embeddings[video_id]
        if video_id == current_video_id or video_id in disliked_ids:
            continue
        protected = video_id in liked_ids
        if not protected and any(
            cosine(vector, dislike) > dislike_threshold for dislike in dislike_vectors
        ):
            continue
        similarity = cosine(vector, query)
        if not protected and floor is not None and similarity < floor:
            continue
        score = similarity
        if not protected and negative_exemplars:
            score -= negative_penalty * max(
                weight * cosine(vector, neg) for neg, weight in negative_exemplars
            )
        if recent_vectors:
            score -= recent_penalty * max(
                cosine(vector, recent) for recent in recent_vectors
            )
        scored.append((video_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def diversify_scored(
    embeddings: Mapping[str, Vector],
    scored: Sequence[tuple[str, float]],
    *,
    top_n: int = DIVERSITY_TOP_N,
    diversity_lambda: float = DIVERSITY_LAMBDA,
) -> list[tuple[str, float]]:
    """Greedy MMR re-ranking over the top ``top_n`` scored candidates.

    Iteratively pick the candidate maximising
    ``score - diversity_lambda * max_cosine_to_already_selected`` (no penalty
    for the first pick), so a near-duplicate of an earlier pick drops below
    a slightly lower-scored but dissimilar candidate. Candidates past the
    top-``top_n`` window keep their relative order untouched. Original
    scores are preserved in the returned pairs; ties go to the earlier
    entry in ``scored`` (callers pass it best-first), keeping this
    deterministic.
    """
    if top_n <= 1 or len(scored) <= 1:
        return list(scored)
    head = list(scored[:top_n])
    tail = list(scored[top_n:])
    selected: list[tuple[str, float]] = []
    remaining = head[:]
    while remaining:
        best_index = 0
        best_value: float | None = None
        for index, (video_id, score) in enumerate(remaining):
            penalty = 0.0
            vector = embeddings.get(video_id)
            if vector is not None and selected:
                similarities = [
                    cosine(vector, embeddings[picked])
                    for picked, _ in selected
                    if picked in embeddings
                ]
                penalty = max(similarities) if similarities else 0.0
            value = score - diversity_lambda * penalty
            if best_value is None or value > best_value:
                best_value = value
                best_index = index
        selected.append(remaining.pop(best_index))
    return [*selected, *tail]


def scored_auto_next_v2_picks(
    embeddings: Mapping[str, Vector],
    events: Iterable[FeedbackEvent],
    *,
    current_video_id: str = "",
    candidate_ids: Iterable[str] | None = None,
    recent_video_ids: Iterable[str] = (),
    now: float | None = None,
) -> list[tuple[str, float]]:
    """Raw Rocchio scores over ``candidate_ids`` (all embeddings when
    ``None``), best first, before any diversity re-ranking.

    The session needs the scores themselves so it can subtract its
    same-artist penalty and re-sort before diversifying. Skip exemplars
    decay with a :data:`SKIP_HALF_LIFE_SECONDS` (7-day) half-life — each
    skipped track's weight is the strongest decayed weight among its skip
    events — and a skip is ignored entirely when the track's latest
    explicit rating is ``like`` (the like supersedes the older skip).
    Tracks whose latest recommendation mark is ``rec_bad`` join the
    negatives at :data:`RECOMMEND_BAD_WEIGHT` (soft penalty only, never the
    hard filter), unless their latest explicit rating is ``like``.
    Dislikes join the negatives inside :func:`rank_candidates` via the
    ratings, at full weight regardless of any decayed skip weight.
    """
    now_value = time.time() if now is None else now
    event_list = list(events)
    ratings = latest_ratings(event_list)
    negative_weights: dict[str, float] = {}
    for event in event_list:
        if event.kind != "skip" or ratings.get(event.video_id) == "like":
            continue
        weight = _decayed_weight(
            1.0, SKIP_HALF_LIFE_SECONDS, event.created_at, now_value
        )
        if weight > negative_weights.get(event.video_id, 0.0):
            negative_weights[event.video_id] = weight
    for video_id, mark in latest_recommendations(event_list).items():
        if mark != "rec_bad" or ratings.get(video_id) == "like":
            continue
        if RECOMMEND_BAD_WEIGHT > negative_weights.get(video_id, 0.0):
            negative_weights[video_id] = RECOMMEND_BAD_WEIGHT
    negative_weights = {
        video_id: weight
        for video_id, weight in negative_weights.items()
        if weight > 1e-6
    }
    query = preference_vector(
        embeddings,
        event_list,
        fallback_video_id=current_video_id,
        now=now_value,
    )
    if query is None:
        return []
    return rank_candidates(
        embeddings,
        query,
        current_video_id=current_video_id,
        candidate_ids=candidate_ids,
        ratings=ratings,
        negative_video_ids=list(negative_weights),
        negative_weights=negative_weights,
        recent_video_ids=recent_video_ids,
    )


def pick_auto_next_v2(
    embeddings: Mapping[str, Vector],
    events: Iterable[FeedbackEvent],
    *,
    current_video_id: str = "",
    candidate_ids: Iterable[str] | None = None,
    recent_video_ids: Iterable[str] = (),
    now: float | None = None,
) -> str | None:
    """The full pipeline: preference vector, then ranked candidates.

    The preference vector itself is positives-only; skip and dislike
    exemplars act through the candidate-level alpha penalty (and the
    dislike hard filter) in :func:`rank_candidates`. Returns ``None`` when
    no candidate survives filtering — the caller then falls back to the
    classic queue. Diversity re-ranking never changes the winner (the
    greedy first pick is the top raw score), so the scored head is enough
    here.
    """
    ranked = scored_auto_next_v2_picks(
        embeddings,
        list(events),
        current_video_id=current_video_id,
        candidate_ids=candidate_ids,
        recent_video_ids=recent_video_ids,
        now=now,
    )
    return ranked[0][0] if ranked else None


def ranked_auto_next_v2_picks(
    embeddings: Mapping[str, Vector],
    events: Iterable[FeedbackEvent],
    *,
    current_video_id: str = "",
    candidate_ids: Iterable[str] | None = None,
    recent_video_ids: Iterable[str] = (),
    now: float | None = None,
) -> list[str]:
    """All surviving candidates best-first (the session tries them in order
    until one actually plays), with the top window diversity-re-ranked."""
    ranked = scored_auto_next_v2_picks(
        embeddings,
        list(events),
        current_video_id=current_video_id,
        candidate_ids=candidate_ids,
        recent_video_ids=recent_video_ids,
        now=now,
    )
    diversified = diversify_scored(embeddings, ranked)
    return [video_id for video_id, _score in diversified]
