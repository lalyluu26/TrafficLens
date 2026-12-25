"""Which track of the previous (next) camera is the same vehicle: Re-ID query matching of the KSE 2025 paper.

The original linker compares one mean CLIP vector per track. When the branch encoder has been trained, every crop of the
track votes instead (Algorithm 1): a candidate becomes the identity only if it wins ``P`` votes in a window of ``W``.
The camera graph, the travel-time windows, the plate rule and the class rule of the original project stay in force.
"""

from __future__ import annotations

import functools
import logging

from qdrant_client import models

from .branches import branch_of
from .config import DualSettings
from .matching import vote_identity

logger = logging.getLogger(__name__)
TOP_K = 5  # KSE: "select top-5 most similar IDs"


def install_voting(settings: DualSettings) -> None:
    from trafficlens.pipeline import linking

    by_appearance = linking.CrossCameraLinker._best  # with the ambiguity margin of aifix, when installed

    def same_plate(self, track, found) -> bool:
        return bool(track.plate and found[0].plate == track.plate
                    and min(track.plate_conf, found[0].plate_conf) >= self.weights.plate_confidence)

    def by_vote(self, index, branch, features, encoder, tau, track, vector, cameras, backward, exclude):
        edges = self.topology.predecessors(track.camera_id, cameras) if backward else self.topology.successors(track.camera_id, cameras)
        rankings: list[list[tuple[str, float]]] = [[] for _ in features]
        edge_of = {}
        for edge in edges:
            camera, field, lo, hi = (
                (edge.source, "last_ts", track.first_ts - edge.max_seconds, track.first_ts - edge.min_seconds) if backward
                else (edge.target, "first_ts", track.last_ts + edge.min_seconds, track.last_ts + edge.max_seconds))
            edge_of[camera] = edge
            window = models.Filter(
                must=[models.FieldCondition(key="camera_id", match=models.MatchValue(value=camera)),
                      models.FieldCondition(key="encoder", match=models.MatchValue(value=encoder)),
                      models.FieldCondition(key=field, range=models.Range(gte=lo, lte=hi))],
                must_not=[models.FieldCondition(key="track_id", match=models.MatchAny(any=list(exclude)))] if exclude else None)
            for ranking, found in zip(rankings, index.rankings(branch, features, window, TOP_K), strict=True):
                ranking.extend(found)
        for ranking in rankings:
            ranking.sort(key=lambda item: -item[1])
        vote = vote_identity(rankings, tau, settings.vote_window, settings.vote_count, TOP_K)
        hits = self.vectors.search(vector, linking.VectorFilter(track_ids=[vote.identity]), limit=1) if vote else []
        if not hits:
            return None
        candidate = linking.TrackSignature.from_payload(hits[0].payload)
        dt = track.first_ts - candidate.last_ts if backward else candidate.first_ts - track.last_ts
        # Looked up in the module: 0 for clearly different plates and (aifix) for different classes.
        score = linking.link_score(vote.similarity, dt, edge_of[candidate.camera_id], track, candidate, self.weights)
        logger.info("dualbranch: %s → %s, %d votes, similarity %.3f, link score %.3f", track.track_id, candidate.track_id,
                    vote.votes, vote.similarity, score)
        return (candidate, score) if score > 0 else None

    @functools.wraps(by_appearance)
    def _best(self, track, vector, cameras, threshold, backward, exclude):
        index, branch = getattr(self.vectors, "dual", None), branch_of(track.vehicle_type)
        features, encoder, tau = index.reid_features(branch, track.track_id) if index is not None and branch else ((), None, None)
        tau = tau if settings.vote_tau is None else settings.vote_tau
        if encoder is None or tau is None or len(features) < settings.vote_count:
            return by_appearance(self, track, vector, cameras, threshold, backward, exclude)
        found = by_appearance(self, track, vector, cameras, threshold, backward, exclude) if track.plate else None
        if found and same_plate(self, track, found):
            return found  # a plate that was read twice is stronger than any vote
        return by_vote(self, index, branch, features, encoder, tau, track, vector, cameras, backward, exclude)

    linking.CrossCameraLinker._best = _best
