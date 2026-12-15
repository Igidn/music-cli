"""Auto-next v2 ranking: pure vector maths over track embeddings.

No model, no I/O, no third-party imports — everything here is unit-tested
with synthetic vectors. The session assembles the inputs (embeddings,
feedback events, latest ratings, recently played ids) from the auto-next-v2 store
and asks :func:`rank_candidates` / :func:`pick_auto_next_v2` for a winner.

Preference model: the query vector is built from **positives only**
(explicit likes at weight 1.0, natural completions at a decaying 0.5).
Dislikes and skips deliberately do not enter the vector — with several
similar dislikes they can rotate it away from the whole liked cluster
(the reported negative-score-for-a-liked-track bug). Negatives act at
candidate level instead: a soft penalty plus the hard dislike filter in
:func:`rank_candidates`. With no usable positive feedback the query falls
back to the last played track's embedding, i.e. "radio off this track, by
sound". Explicitly liked candidates are protected from the negative
penalties and the hard filter (an explicit like outranks inferred
similarity to a disliked track); the recent-play fatigue penalty still
applies to them.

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

# Scoring knobs (spec decision 7).
NEGATIVE_PENALTY = 0.5  # alpha: max cosine to a negative exemplar
RECENT_PENALTY = 0.3  # beta: max cosine to a recently played track
# Cosine above this to an explicit dislike => filtered out. NOTE: this is a
# v1 conservative value, uncalibrated for real CLAP cosines — it needs
# calibration against actual embeddings from users' caches before trusting
# it; do not treat 0.9 as a measured constant.
DISLIKE_HARD_THRESHOLD = 0.9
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


def preference_vector(
    embeddings: Mapping[str, Vector],
    events: Iterable[FeedbackEvent],
    *,
    fallback_video_id: str = "",
    now: float | None = None,
) -> tuple[float, ...] | None:
    """Positive-only query vector: normalize(sum(w*pos)).

    Latest explicit likes contribute at full weight (no decay), completions
    at a decaying :data:`COMPLETE_WEIGHT` (30-day half-life). Dislikes and
    skips are ignored here by design (see the module docstring) — they act
    as candidate-level penalties in :func:`rank_candidates`. Tracks without
    an embedding are ignored. Returns ``None`` when there are no usable
    positives and no fallback embedding.
    """
    now = time.time() if now is None else now
    event_list = list(events)
    ratings = latest_ratings(event_list)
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

    for video_id, rating in ratings.items():
        if rating == "like":
            add(video_id, LIKE_WEIGHT)
    for event in event_list:
        if event.kind == "complete":
            add(event.video_id, _complete_weight(event.created_at, now))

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
    recent_video_ids: Iterable[str] = (),
    negative_penalty: float = NEGATIVE_PENALTY,
    recent_penalty: float = RECENT_PENALTY,
    dislike_threshold: float = DISLIKE_HARD_THRESHOLD,
) -> list[tuple[str, float]]:
    """Score candidates, best first.

    ``score = cos(c, q) - alpha*max_j cos(c, neg_j) - beta*max_k cos(c, recent_k)``.
    Negative exemplars are the ``negative_video_ids`` passed in (skips)
    **plus** every explicit dislike resolved from ``ratings`` — both attract
    the alpha penalty. Exact-id dislikes are always excluded, as is any
    other candidate whose cosine to an explicit dislike exceeds
    ``dislike_threshold`` (the conservative hard filter).

    Explicit-like protection: a candidate whose latest rating is ``like``
    is exempt from the hard filter and the alpha penalty — an explicit
    like outranks inferred similarity to a disliked/skipped track. The
    recent-play penalty still applies. Returns ``(video_id, score)`` pairs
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
    # Soft negatives = passed-in exemplars (skips) plus explicit dislikes.
    negative_vectors = [
        embeddings[vid]
        for vid in _unique_ids([*negative_video_ids, *disliked_ids])
        if vid in embeddings
    ]
    recent_vectors = [embeddings[vid] for vid in recent_video_ids if vid in embeddings]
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
        score = cosine(vector, query)
        if not protected and negative_vectors:
            score -= negative_penalty * max(
                cosine(vector, neg) for neg in negative_vectors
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
    same-artist penalty and re-sort before diversifying. Skip exemplar ids
    are de-duplicated (order-stable) before they feed the soft penalty;
    dislikes join them inside :func:`rank_candidates` via the ratings.
    """
    event_list = list(events)
    query = preference_vector(
        embeddings,
        event_list,
        fallback_video_id=current_video_id,
        now=now,
    )
    if query is None:
        return []
    return rank_candidates(
        embeddings,
        query,
        current_video_id=current_video_id,
        candidate_ids=candidate_ids,
        ratings=latest_ratings(event_list),
        negative_video_ids=_unique_ids(
            e.video_id for e in event_list if e.kind == "skip"
        ),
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
