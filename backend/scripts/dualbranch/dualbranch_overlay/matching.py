"""Score fusion, match control and pruning of MVR, and the Re-ID voting of the KSE 2025 paper. NumPy only."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------------------------------- MVR, Eq. 6 and 7
def fuse_descriptions(scores: np.ndarray, w_each: float = 0.5, w_max: float = 0.5, first: int = 3) -> np.ndarray:
    """MVR Eq. 6 over axis 0 (one row per description): ``(w1·Σ_{i≤3} V_i + w2·max_i V_i)·1/2``.

    The result is divided by its largest possible value, so scores in [0, 1] stay in [0, 1]; for a fixed number of
    descriptions this only rescales Eq. 6 and never changes a ranking."""
    v = np.asarray(scores, dtype=float)
    n = min(first, v.shape[0])
    return (w_each * v[:n].sum(axis=0) + w_max * v.max(axis=0)) / (w_each * n + w_max)


def fuse_motion(video: np.ndarray, motion: np.ndarray, w_motion: float = 0.5, w_video: float = 0.5) -> np.ndarray:
    """MVR Eq. 7: ``V_f = w_m·V_m + w_v·V_v``."""
    return w_motion * np.asarray(motion, dtype=float) + w_video * np.asarray(video, dtype=float)


# ------------------------------------------------------------------------------------------------- MVR, Algorithm 1 (MCS)
def match_control(matrix: np.ndarray, th: float) -> np.ndarray:
    """Match Control System: when row r and column c are each other's best match, ``th`` is subtracted from the rest of
    column c, so a video taken by one text becomes less attractive to the others. ``th`` is not given in the paper.

    Rows are visited in order and see the subtractions of the rows before them, as in Algorithm 1."""
    m = np.array(matrix, dtype=float)
    if th <= 0 or m.size == 0:
        return m
    for row in range(m.shape[0]):
        column = int(np.argmax(m[row]))
        if int(np.argmax(m[:, column])) == row and np.isfinite(m[row, column]):
            keep = m[row, column]
            m[:, column] -= th
            m[row, column] = keep
    return m


# ----------------------------------------------------------------------------------- MVR, Algorithm 2 (pruning)
HIGHLY, LIKELY, MODERATELY, IRRELEVANT = range(4)  # the order in which Algorithm 2 returns its lists


def pruning_level(same_type: bool, same_colour: bool, directions: Sequence[str], wanted: Sequence[str]) -> int:
    """List of Algorithm 2 for one track. Type and colour must both match; then the directions are compared: all of
    them → highly, at least 70 % → moderately, otherwise likely relevant."""
    if not (same_type and same_colour):
        return IRRELEVANT
    found = set(directions)
    share = sum(d in found for d in wanted) / len(wanted) if wanted else 1.0
    if share == 1.0:
        return HIGHLY
    return MODERATELY if share >= 0.7 else LIKELY


def prune(ranking: Sequence[Hashable], levels: Mapping[Hashable, int]) -> list[Hashable]:
    """Stable re-ordering of a ranking by pruning level: nothing is removed."""
    return sorted(ranking, key=lambda item: levels.get(item, IRRELEVANT))


# ------------------------------------------------------------------------------- KSE 2025, Algorithm 1 (Re-ID query matching)
@dataclass(frozen=True)
class Vote:
    identity: str
    votes: int
    similarity: float  # mean similarity of the features that voted for the identity


def identity_ranking(feature: np.ndarray, pools: Mapping[str, np.ndarray]) -> list[tuple[str, float]]:
    """Identities by cosine similarity with ``feature``; an identity counts with the best feature of its pool."""
    f = np.asarray(feature, dtype=float)
    f = f / max(float(np.linalg.norm(f)), 1e-12)
    out = []
    for identity, pool in pools.items():
        p = np.atleast_2d(np.asarray(pool, dtype=float))
        out.append((identity, float((p @ f / np.maximum(np.linalg.norm(p, axis=1), 1e-12)).max())))
    return sorted(out, key=lambda item: -item[1])


def vote_identity(
    rankings: Sequence[Sequence[tuple[str, float]]], tau: float, window: int, votes: int, top_k: int = 5
) -> Vote | None:
    """KSE Algorithm 1. ``rankings``: per feature of the new track, in time order, the identities of the other camera
    with their similarity, best first. For each feature the ``top_k`` identities above ``tau`` are kept and the best one
    enters a buffer of size ``window``; an identity that is in the buffer ``votes`` times is the global identity.
    None: no agreement, the track keeps its local identity."""
    if votes > window:
        raise ValueError(f"votes ({votes}) cannot exceed the window ({window})")
    buffer: deque[tuple[str, float] | None] = deque(maxlen=window)
    for ranking in rankings:
        candidates = [item for item in ranking[:top_k] if item[1] > tau]
        buffer.append(candidates[0] if candidates else None)
        counts = Counter(item[0] for item in buffer if item is not None)
        if counts and counts.most_common(1)[0][1] >= votes:
            winner, n = counts.most_common(1)[0]
            return Vote(winner, n, float(np.mean([s for i, s in (b for b in buffer if b) if i == winner])))
    return None


# ------------------------------------------------------------------------------------------------------ retrieval metrics
def retrieval_metrics(scores: np.ndarray, relevant: Sequence[int], ks: Sequence[int] = (1, 5, 10)) -> dict[str, float]:
    """MRR and Recall@K of a (queries × items) matrix; ``relevant[i]`` is the only right item of query i. Ties count
    against the query, so a constant matrix does not look perfect."""
    s = np.asarray(scores, dtype=float)
    target = s[np.arange(len(s)), np.asarray(relevant)]
    ranks = (s >= target[:, None]).sum(axis=1)
    out = {"MRR": float((1.0 / ranks).mean())}
    out.update({f"R@{k}": float((ranks <= k).mean()) for k in ks})
    return out
