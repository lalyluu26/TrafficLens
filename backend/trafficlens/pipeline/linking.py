"""Cross-camera identity linking (MTMC, thesis section 2.3).

``S(i, j) = α·s_app + β·s_st + γ·s_plate`` over candidate pairs that satisfy the topology edge and its
travel-time window. An exact, confident plate match acts as a hard link; clearly different plates veto.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..domain.topology import Edge, Topology
from ..infra.vectors import VectorFilter, VectorHit, VectorIndex
from ..nlq.parser import plate_distance


@dataclass(frozen=True)
class LinkWeights:
    appearance: float
    spatiotemporal: float
    plate: float
    plate_confidence: float
    min_appearance: float = 0.0  # cosine floor for Re-ID embeddings (0 disables, e.g. CLIP mode)
    same_type_only: bool = False  # paper's Re-ID query compares only the same vehicle class
    same_color_only: bool = False  # avoid linking a red vehicle to a confidently white one
    color_min_confidence: float = 0.35


_COLOR_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"white", "gray", "silver"}),
    frozenset({"red", "orange", "brown"}),
)


def colors_compatible(a: str | None, b: str | None) -> bool:
    """Exact colour match, tolerating adjacent CLIP labels (white/gray/silver, red/orange/brown)."""
    if not a or not b or a == b:
        return True
    return any(a in group and b in group for group in _COLOR_GROUPS)


def multi_shot_similarity(
    query_embeddings: list[list[float]] | None,
    candidate_embeddings: list[list[float]] | None,
    *,
    top_k: int = 2,
) -> float | None:
    """Best-view cosine agreement between two tracks' multi-shot appearance banks.

    Instead of comparing only the average embedding (which blurs distinctive details), every
    stored query view is matched to its best stored candidate view; the mean of the best
    ``top_k`` query-view scores is the voted appearance score.  Falls back to ``None`` when
    either side has no multi-shot data (old payloads) so callers can use Qdrant's primary score.
    """
    if not query_embeddings or not candidate_embeddings:
        return None
    try:
        q = np.asarray(query_embeddings, dtype=np.float32)
        c = np.asarray(candidate_embeddings, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if q.ndim != 2 or c.ndim != 2 or q.shape[1] != c.shape[1] or not q.size or not c.size:
        return None
    q_norm = np.linalg.norm(q, axis=1, keepdims=True)
    c_norm = np.linalg.norm(c, axis=1, keepdims=True)
    if np.any(q_norm <= 1e-8) or np.any(c_norm <= 1e-8):
        return None
    similarities = (q / q_norm) @ (c / c_norm).T
    per_query = similarities.max(axis=1)  # each query shot picks its best candidate view
    k = max(1, min(int(top_k), per_query.shape[0]))
    best = np.sort(per_query)[::-1][:k]
    return float(best.mean())


@dataclass(frozen=True)
class TrackSignature:
    track_id: str
    camera_id: str
    vehicle_type: str
    plate: str | None
    plate_conf: float
    first_ts: float
    last_ts: float
    global_id: str | None = None
    color: str | None = None
    color_conf: float = 0.0
    embeddings: tuple[tuple[float, ...], ...] = ()

    @classmethod
    def from_payload(cls, payload: dict) -> "TrackSignature":
        raw_embeddings = payload.get("embeddings") or []
        embeddings: list[tuple[float, ...]] = []
        if isinstance(raw_embeddings, list):
            for vector in raw_embeddings:
                if isinstance(vector, (list, tuple)) and vector:
                    try:
                        embeddings.append(tuple(float(v) for v in vector))
                    except (TypeError, ValueError):
                        continue
        return cls(
            track_id=str(payload["track_id"]),
            camera_id=str(payload["camera_id"]),
            vehicle_type=str(payload.get("vehicle_type") or ""),
            plate=payload.get("plate") or None,
            plate_conf=float(payload.get("plate_conf") or 0.0),
            first_ts=float(payload["first_ts"]),
            last_ts=float(payload["last_ts"]),
            global_id=payload.get("global_id") or None,
            color=payload.get("color") or None,
            color_conf=float(payload.get("color_conf") or 0.0),
            embeddings=tuple(embeddings),
        )


def spatiotemporal_score(dt: float, edge: Edge) -> float:
    """1.0 at the centre of the expected travel-time window, 0.5 at its borders, 0 outside."""
    if dt < edge.min_seconds or dt > edge.max_seconds:
        return 0.0
    half = max((edge.max_seconds - edge.min_seconds) / 2, 1e-6)
    centre = edge.min_seconds + half
    return 1.0 - 0.5 * abs(dt - centre) / half


def link_score(
    appearance: float, dt: float, edge: Edge, a: TrackSignature, b: TrackSignature, w: LinkWeights
) -> float:
    s_st = spatiotemporal_score(dt, edge)
    if s_st == 0.0:
        return 0.0
    type_mismatch = bool(a.vehicle_type and b.vehicle_type and a.vehicle_type != b.vehicle_type)
    if type_mismatch and w.same_type_only:
        return 0.0
    if (
        w.same_color_only
        and a.color
        and b.color
        and min(a.color_conf, b.color_conf) >= w.color_min_confidence
        and not colors_compatible(a.color, b.color)
    ):
        return 0.0
    total = w.appearance * appearance + w.spatiotemporal * s_st
    weight = w.appearance + w.spatiotemporal
    distance = None
    if a.plate and b.plate and min(a.plate_conf, b.plate_conf) >= w.plate_confidence:
        distance = plate_distance(a.plate, b.plate)
        if distance == 0:
            return max(0.95, (total + w.plate) / (weight + w.plate))
        if distance >= 3:
            return 0.0
    # Appearance floor: in Re-ID mode a low cosine from a different vehicle must not be rescued by
    # a perfect spatiotemporal score (the old CLIP thresholds are on a different scale).
    if appearance < w.min_appearance:
        return 0.0
    if distance == 1:
        total += w.plate * 0.5
        weight += w.plate
    score = total / weight
    if type_mismatch:
        score *= 0.85
    return score


def _with_shots(track: TrackSignature, embeddings: list[list[float]] | None) -> TrackSignature:
    """The shots travel on the signature: the aifix and dualbranch overlays replace ``_best`` with its original arguments."""
    return replace(track, embeddings=tuple(tuple(v) for v in embeddings)) if embeddings else track


class CrossCameraLinker:
    def __init__(self, vectors: VectorIndex, topology: Topology, weights: LinkWeights) -> None:
        self.vectors = vectors
        self.topology = topology
        self.weights = weights

    def best_successor(
        self,
        track: TrackSignature,
        vector: list[float],
        cameras: list[str],
        threshold: float,
        exclude: list[str],
        embeddings: list[list[float]] | None = None,
    ) -> tuple[TrackSignature, float] | None:
        return self._best(_with_shots(track, embeddings), vector, cameras, threshold, backward=False, exclude=exclude)

    def best_previous(
        self,
        track: TrackSignature,
        vector: list[float],
        cameras: list[str],
        threshold: float,
        exclude: list[str],
        embeddings: list[list[float]] | None = None,
    ) -> tuple[TrackSignature, float] | None:
        return self._best(_with_shots(track, embeddings), vector, cameras, threshold, backward=True, exclude=exclude)

    def _best(
        self,
        track: TrackSignature,
        vector: list[float],
        cameras: list[str],
        threshold: float,
        backward: bool,
        exclude: list[str],
    ) -> tuple[TrackSignature, float] | None:
        edges = (
            self.topology.predecessors(track.camera_id, cameras)
            if backward
            else self.topology.successors(track.camera_id, cameras)
        )
        query_embeddings = [list(v) for v in track.embeddings] or None
        best: tuple[TrackSignature, float] | None = None
        for edge in edges:
            if backward:  # candidate left edge.source and later appeared as ``track`` at edge.target
                flt = VectorFilter(
                    camera_ids=[edge.source],
                    last_ts_min=track.first_ts - edge.max_seconds,
                    last_ts_max=track.first_ts - edge.min_seconds,
                    exclude_track_ids=exclude,
                )
            else:
                flt = VectorFilter(
                    camera_ids=[edge.target],
                    first_ts_min=track.last_ts + edge.min_seconds,
                    first_ts_max=track.last_ts + edge.max_seconds,
                    exclude_track_ids=exclude,
                )
            # The average vector broadens recall, then every stored shot is searched as well so
            # a candidate cannot be missed just because averaging blurred its best view.
            primary_hits: list[VectorHit] = self.vectors.search(vector, flt, limit=24)
            payloads: dict[str, dict] = {h.track_id: h.payload for h in primary_hits}
            primary_scores: dict[str, float] = {h.track_id: h.score for h in primary_hits}
            for query in query_embeddings or []:
                for hit in self.vectors.search(query, flt, limit=12):
                    payloads.setdefault(hit.track_id, hit.payload)
            for track_id, payload in payloads.items():
                cand = TrackSignature.from_payload(payload)
                appearance = multi_shot_similarity(
                    query_embeddings,
                    [list(v) for v in cand.embeddings] if cand.embeddings else None,
                )
                if appearance is None:
                    appearance = primary_scores.get(track_id, 0.0)
                dt = track.first_ts - cand.last_ts if backward else cand.first_ts - track.last_ts
                score = link_score(appearance, dt, edge, track, cand, self.weights)
                if score >= threshold and (best is None or score > best[1]):
                    best = (cand, score)
        return best
